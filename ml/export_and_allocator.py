#!/usr/bin/env python3
"""Export real slow-vs-rest model JSON for live demo + allocator backtest.
Data stays PC quarantine; outputs aggregate metrics + model coefficients only.
Allocator: OOF urgency (base blend, same grouped folds) vs FIFO vs random,
with quality gate and per-rescuer cap. No raw rows/IDs emitted.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from train_ml_v3 import (CAT_COLS, NUM_COLS, SEED, build, load_rows, fit_pair,
                         pred_pair, text_feats)
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def main():
    data=Path(sys.argv[1]); outdir=Path(sys.argv[2])
    rows=load_rows(data/"train.csv")
    y=np.array([int(r["AdoptionSpeed"]) for r in rows]); slow=(y>=3).astype(int)
    groups=np.array([r["RescuerID"] for r in rows])
    cats,nums,texts=build(rows)
    # --- OOF urgency via base blend (same outer folds/seed as v2/v3) ---
    oof=np.zeros(len(y)); oof3=np.zeros(len(y))
    cv=StratifiedGroupKFold(5,shuffle=True,random_state=SEED)
    for tr,va in cv.split(cats,y,groups):
        assert not set(groups[tr]) & set(groups[va])
        m=fit_pair(cats[tr],nums[tr],[texts[i] for i in tr],y[tr])
        p=pred_pair(m,cats[va],nums[va],[texts[i] for i in va])
        base=(0.5*p["logreg_base"]+0.5*p["hgb_base"]); text=(0.5*p["logreg_text"]+0.5*p["hgb_text"])
        oof[va]=base[:,3:].sum(1); oof3[va]=(0.5*base+0.5*text)[:,3:].sum(1)
    # quality gate: at least 1 photo, description >= 20 chars, health known (!=3)
    photo=nums[:,NUM_COLS.index("PhotoAmt")]
    desc_len=np.array([len(t) for t in texts])
    health=cats[:,CAT_COLS.index("Health")]
    gate=(photo>=1)&(desc_len>=30)&(health!="3")
    def alloc(order,k,cap=None):
        sel=[]; per={}
        for i in order:
            if not gate[i]: continue
            if cap and per.get(groups[i],0)>=cap: continue
            sel.append(i); per[groups[i]]=per.get(groups[i],0)+1
            if len(sel)>=k: break
        sel=np.array(sel)
        return {"n_selected":int(len(sel)),
                "slow_share":round(float(slow[sel].mean()),4),
                "captures_slow_share":round(float(slow[sel].sum()/slow.sum()),4),
                "unique_rescuers":int(len(set(groups[sel]))),
                "max_per_rescuer":int(max(per.values())) if per else 0,"max_rescuer_share":round(float(max(per.values())/max(len(sel),1)),4) if per else 0}
    rng=np.random.default_rng(SEED); backtest={}
    for frac in (0.05,0.10,0.20):
        k=int(round(frac*len(y)))
        rand=[alloc(rng.permutation(len(y)),k) for _ in range(100)]
        backtest[f"budget_top{int(frac*100)}pct"]={
          "v2_urgency":alloc(np.argsort(-oof),k),
          "v3_urgency":alloc(np.argsort(-oof3),k),
          "v3_rescuer_cap20pct":alloc(np.argsort(-oof3),k,cap=max(1,int(0.2*k))),
          "fifo":alloc(np.arange(len(y)),k),
          "random_mean_slow_share":round(float(np.mean([r["slow_share"] for r in rand])),4),
          "random_mean_captures":round(float(np.mean([r["captures_slow_share"] for r in rand])),4)}
    top=np.argsort(-oof3)[:int(0.1*len(y))]
    backtest["v3_top_decile"]={"pred_mean":round(float(oof3[top].mean()),4),
      "obs_slow_rate":round(float(slow[top].mean()),4),
      "abs_gap_ece_top_decile":round(float(abs(oof3[top].mean()-slow[top].mean())),4)}
    backtest["quality_gate"]="PhotoAmt>=1, description>=30 chars, health known"
    backtest["quality_gate_pass_rate"]=round(float(gate.mean()),4)
    backtest["base_slow_rate"]=round(float(slow.mean()),4)
    # --- Final binary slow model export (logreg: cats + nums + word TF-IDF) ---
    pre=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),list(range(len(CAT_COLS)))),
        ("num",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),list(range(len(CAT_COLS),len(CAT_COLS)+len(NUM_COLS))))])
    Xpre=pre.fit_transform(np.hstack([cats,nums.astype(object)]))
    tf=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=3000,sublinear_tf=True,strip_accents="unicode")
    X=sparse.hstack([sparse.csr_matrix(Xpre),tf.fit_transform(texts)]).tocsr()
    lr=LogisticRegression(C=1.0,max_iter=1200,random_state=SEED); lr.fit(X,slow)
    coef=lr.coef_[0]; n_pre=Xpre.shape[1]
    enc=pre.named_transformers_["cat"]; scaler=pre.named_transformers_["num"].named_steps["s"]
    imputer=pre.named_transformers_["num"].named_steps["i"]
    # one-hot layout: per cat col, categories_ kept (min_frequency buckets rest as infrequent)
    cat_layout=[]; pos=0
    for j,col in enumerate(CAT_COLS):
        kept=[str(c) for c in enc.categories_[j]]
        # infrequent category bucket exists if any category was infrequent
        n_out=len(kept)
        cat_layout.append({"col":col,"categories":kept,"coef":[round(float(x),5) for x in coef[pos:pos+n_out]]})
        pos+=n_out
    # NOTE: if infrequent bucket present, pos may misalign; verify width
    assert pos<=n_pre, (pos,n_pre)
    num_coef=coef[n_pre-len(NUM_COLS):n_pre]
    model={"kind":"pawpulse_slow_logreg_v1","target":"P(AdoptionSpeed>=3)",
      "intercept":round(float(lr.intercept_[0]),5),
      "cat_layout":cat_layout,"cat_width":int(pos),"pre_width":int(n_pre),
      "num_cols":NUM_COLS,"num_median":[round(float(x),5) for x in imputer.statistics_],
      "num_mean":[round(float(x),5) for x in scaler.mean_],
      "num_scale":[round(float(x),5) for x in scaler.scale_],
      "num_coef":[round(float(x),5) for x in num_coef],
      "tfidf_vocab":{t:int(i) for t,i in tf.vocabulary_.items()},
      "tfidf_idf":[round(float(x),5) for x in tf.idf_],
      "tfidf_coef":[round(float(x),5) for x in coef[n_pre:]],
      "note":"Real coefficients trained on quarantined starter train.csv. TF-IDF sublinear, L2 norm. Description text scored client-side only."}
    (outdir/"model_export.json").write_text(json.dumps(model),encoding="utf-8")
    (outdir/"allocator_backtest.json").write_text(json.dumps(backtest,indent=2),encoding="utf-8")
    print(json.dumps(backtest,indent=2))
    print("export bytes",(outdir/"model_export.json").stat().st_size,"cat_width",pos,"pre_width",n_pre)
if __name__=="__main__": main()
