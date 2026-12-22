#!/usr/bin/env python3
"""PawPulse ML v3: text features + inner-fold tuning + calibration.

Same outer exam as ML v2: 5-fold StratifiedGroupKFold on RescuerID, seed
20261222, pooled OOF. Competition data stays in PC quarantine; only aggregate
metrics/coefficients are emitted. No raw rows, names, descriptions, or IDs.

Variants (outer OOF, for comparison):
  base_blend        v2 recipe (logreg one-hot + HGB categorical, 50/50)
  logreg_text       logreg on one-hot + numeric + word TF-IDF + char TF-IDF
  hgb_text_svd      HGB categorical + numeric + sentiment + TF-IDF SVD(48)
  blend_text        50/50 logreg_text + hgb_text_svd
  blend_all         50/50 base_blend + blend_text
Chosen final: blend_text with blend weight, temperature, isotonic slow
recalibration, and ordinal expected-score thresholds ALL tuned on inner
3-fold grouped OOF inside each outer training fold (never on the exam).
"""
import csv, json, math, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize

SEED = 20261222; N_SPLITS = 5; INNER = 3; RARE_MIN = 20
CAT_COLS = ["Type","Breed1","Breed2","Gender","Color1","Color2","Color3",
            "MaturitySize","FurLength","Vaccinated","Dewormed","Sterilized","Health","State"]
BASE_NUM = ["Age","Quantity","Fee","VideoAmt","PhotoAmt","desc_len","desc_words",
            "name_present","breed2_present","color_count","age_x_photo"]
LEX = {
 "pos": "love loving sweet friendly playful happy gentle adorable cute affectionate cuddly loyal smart healthy active cheerful manja comel sayang jinak aktif sihat".split(),
 "neg": "shy scared fearful aggressive sick injured weak blind deaf disabled senior old stray abandoned suffering pain cacat sakit tua takut garang".split(),
 "urgent": "urgent urgently asap immediately desperate emergency help please rescue foster adopt adoption segera tolong bantu".split(),
 "health": "vaccinated vaccine dewormed sterilized neutered spayed vet healthy treatment medicine vaksin ubat mandul".split(),
 "trained": "trained litter toilet leash obedient calm quiet independent pandai terlatih".split(),
 "story": "found rescued roadside drain market abandoned dumped owner moved died terbuang dijumpai pasar longkang".split(),
}
TEXT_NUM = ["sent_pos","sent_neg","sent_urgent","sent_health","sent_trained","sent_story",
            "sent_net","exclaim_rate","question_rate","caps_ratio","digit_rate",
            "nonascii_rate","avg_word_len","has_phone","has_url","line_breaks","desc_missing"]
NUM_COLS = BASE_NUM + TEXT_NUM

def load_rows(p):
    with open(p, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))

def text_feats(desc):
    d = desc or ""; words = re.findall(r"[a-z]+", d.lower()); n = max(len(words),1)
    wc = Counter(words); out = {}
    for k, lex in LEX.items(): out["sent_"+k] = sum(wc[w] for w in lex)/n
    out["sent_net"] = out["sent_pos"] - out["sent_neg"]
    chars = max(len(d),1); letters = [c for c in d if c.isalpha()]
    out.update({
      "exclaim_rate": d.count("!")/n, "question_rate": d.count("?")/n,
      "caps_ratio": (sum(c.isupper() for c in letters)/max(len(letters),1)),
      "digit_rate": sum(c.isdigit() for c in d)/chars,
      "nonascii_rate": sum(ord(c)>127 for c in d)/chars,
      "avg_word_len": (sum(len(w) for w in words)/n),
      "has_phone": 1.0 if re.search(r"\d{3}[-\s]?\d{3,4}[-\s]?\d{4}", d) else 0.0,
      "has_url": 1.0 if ("http" in d.lower() or "www." in d.lower()) else 0.0,
      "line_breaks": math.log1p(d.count("\n")),
      "desc_missing": 1.0 if not d.strip() else 0.0})
    return out

def build(rows):
    cats, nums, texts = [], [], []
    for r in rows:
        desc = r.get("Description") or ""; age = float(r["Age"] or 0); photo = float(r["PhotoAmt"] or 0)
        num = {"Age":age,"Quantity":float(r["Quantity"] or 1),"Fee":math.log1p(float(r["Fee"] or 0)),
               "VideoAmt":float(r["VideoAmt"] or 0),"PhotoAmt":photo,
               "desc_len":math.log1p(len(desc)),"desc_words":math.log1p(len(desc.split())),
               "name_present":1.0 if (r.get("Name") or "").strip() else 0.0,
               "breed2_present":1.0 if int(r["Breed2"] or 0) else 0.0,
               "color_count":float(sum(1 for c in ("Color1","Color2","Color3") if int(r[c] or 0))),
               "age_x_photo":math.log1p(age)*photo}
        num.update(text_feats(desc))
        cats.append([str(r[c]) for c in CAT_COLS]); nums.append([num[k] for k in NUM_COLS])
        texts.append(desc.lower())
    return np.array(cats,dtype=object), np.array(nums,float), texts

def encode_cats(tr, va):
    a=np.full(tr.shape,np.nan); b=np.full(va.shape,np.nan)
    for j in range(tr.shape[1]):
        counts=Counter(tr[:,j]); kept=[v for v,n in counts.items() if n>=RARE_MIN]
        code={v:i for i,v in enumerate(sorted(kept))}; rare=len(code)
        a[:,j]=[code.get(v,rare) for v in tr[:,j]]
        b[:,j]=[(code[v] if v in code else rare) if v in counts else np.nan for v in va[:,j]]
    return a,b

def make_hgb(reg=False):
    kw = dict(max_iter=500,learning_rate=0.04,min_samples_leaf=40,l2_regularization=5.0) if reg else \
         dict(max_iter=350,learning_rate=0.06,min_samples_leaf=20,l2_regularization=1.0)
    return HistGradientBoostingClassifier(max_leaf_nodes=31,early_stopping=False,random_state=SEED,**kw)

def align(model,X):
    p=model.predict_proba(X); out=np.zeros((X.shape[0],5))
    for i,c in enumerate(model.classes_): out[:,int(c)]=p[:,i]
    return out

class TextFeats:
    """Word+char TF-IDF fitted on training fold only; SVD view for HGB."""
    def fit(self,texts):
        self.word=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=4000,sublinear_tf=True,strip_accents="unicode")
        self.char=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=5,max_features=2000,sublinear_tf=True)
        W=self.word.fit_transform(texts); self.char.fit(texts)
        self.svd=TruncatedSVD(n_components=48,random_state=SEED); self.svd.fit(W)
        return self
    def sparse(self,texts):
        return sparse.hstack([self.word.transform(texts),self.char.transform(texts)]).tocsr()
    def dense(self,texts):
        return normalize(self.svd.transform(self.word.transform(texts)))

def logreg_base(cats,nums,y):
    X=np.hstack([cats,nums[:,:len(BASE_NUM)].astype(object)])
    pre=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore",min_frequency=RARE_MIN),list(range(len(CAT_COLS)))),
        ("num",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),list(range(len(CAT_COLS),len(CAT_COLS)+len(BASE_NUM))))])
    m=Pipeline([("pre",pre),("lr",LogisticRegression(C=1.0,max_iter=1000,random_state=SEED))]); m.fit(X,y); return m
def logreg_base_pred(m,cats,nums):
    return align(m,np.hstack([cats,nums[:,:len(BASE_NUM)].astype(object)]))

def logreg_text(cats,nums,texts,y,tf):
    pre=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore",min_frequency=RARE_MIN),list(range(len(CAT_COLS)))),
        ("num",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),list(range(len(CAT_COLS),len(CAT_COLS)+len(NUM_COLS))))])
    Xpre=pre.fit_transform(np.hstack([cats,nums.astype(object)]))
    X=sparse.hstack([sparse.csr_matrix(Xpre),tf.sparse(texts)]).tocsr()
    lr=LogisticRegression(C=2.0,max_iter=1200,random_state=SEED); lr.fit(X,y)
    return (pre,lr)
def logreg_text_pred(model,cats,nums,texts,tf):
    pre,lr=model
    X=sparse.hstack([sparse.csr_matrix(pre.transform(np.hstack([cats,nums.astype(object)]))),tf.sparse(texts)]).tocsr()
    return align(lr,X)

def hgb_fit(cats_tr,nums_tr,extra_tr,y,reg=False):
    ctr,_=encode_cats(cats_tr,cats_tr)
    parts=[ctr,nums_tr]+([extra_tr] if extra_tr is not None else [])
    m=make_hgb(reg); m.set_params(categorical_features=list(range(len(CAT_COLS))))
    m.fit(np.hstack(parts),y); return m
def hgb_pred(m,cats_tr,cats_va,nums_va,extra_va):
    _,cva=encode_cats(cats_tr,cats_va)
    parts=[cva,nums_va]+([extra_va] if extra_va is not None else [])
    return align(m,np.hstack(parts))

def fit_pair(cats,nums,texts,y):
    """Return dict of component proba predictors fitted on given rows."""
    tf=TextFeats().fit(texts)
    lb=logreg_base(cats,nums,y)
    hb=hgb_fit(cats,nums[:,:len(BASE_NUM)],None,y)
    lt=logreg_text(cats,nums,texts,y,tf)
    ht=hgb_fit(cats,nums,tf.dense(texts),y)
    return {"tf":tf,"lb":lb,"hb":hb,"lt":lt,"ht":ht,"cats_tr":cats}
def pred_pair(models,cats,nums,texts):
    tf=models["tf"]; ctr=models["cats_tr"]
    return {
      "logreg_base": logreg_base_pred(models["lb"],cats,nums),
      "hgb_base": hgb_pred(models["hb"],ctr,cats,nums[:,:len(BASE_NUM)],None),
      "logreg_text": logreg_text_pred(models["lt"],cats,nums,texts,tf),
      "hgb_text": hgb_pred(models["ht"],ctr,cats,nums,tf.dense(texts))}

def qwk(y,pred): return float(cohen_kappa_score(y,pred,weights="quadratic"))
def slow_ece(y,p):
    ys=(y>=3).astype(int); ece=0.0; bins=[]
    for lo in np.arange(0,1,0.1):
        m=(p>=lo)&(p<lo+0.1 if lo<0.9 else p<=1)
        if m.sum():
            bins.append({"bin":[round(float(lo),1),round(float(lo+0.1),1)],"n":int(m.sum()),
                         "pred_mean":round(float(p[m].mean()),4),"obs_rate":round(float(ys[m].mean()),4)})
            ece+=m.mean()*abs(p[m].mean()-ys[m].mean())
    return float(ece),bins
def score(y,proba,pred=None,p_slow=None):
    pred=proba.argmax(1) if pred is None else pred
    ps=proba[:,3:].sum(1) if p_slow is None else p_slow
    ece,bins=slow_ece(y,ps)
    return {"qwk":round(qwk(y,pred),4),"qwk_argmax":round(qwk(y,proba.argmax(1)),4),
      "accuracy":round(float((pred==y).mean()),4),
      "mae_expected":round(float(np.abs(proba@np.arange(5)-y).mean()),4),
      "log_loss":round(float(log_loss(y,np.clip(proba,1e-12,1),labels=[0,1,2,3,4])),4),
      "slow_auc":round(float(roc_auc_score((y>=3).astype(int),ps)),4),
      "slow_ece":round(ece,4),"slow_brier":round(float(np.mean((ps-(y>=3))**2)),4),
      "calibration_bins":bins}
def boost(y,p):
    o=np.argsort(-p); ys=(y>=3).astype(float); out={"base_slow_rate":round(float(ys.mean()),4)}
    for f in (0.1,0.2,0.3):
        k=int(round(f*len(y)))
        out[f"top{int(f*100)}pct_slow_rate"]=round(float(ys[o[:k]].mean()),4)
        out[f"top{int(f*100)}pct_captures_slow_share"]=round(float(ys[o[:k]].sum()/ys.sum()),4)
    return out

def tune_thresholds(y,expected):
    th=np.array([0.5,1.5,2.5,3.5],float)
    def pred(t): return np.digitize(expected,t)
    best=qwk(y,pred(th))
    for _ in range(3):
        for j in range(4):
            for cand in np.quantile(expected,np.linspace(0.05,0.95,37)):
                t=th.copy(); t[j]=cand
                if np.any(np.diff(t)<=0.05): continue
                s=qwk(y,pred(t))
                if s>best: best, th = s, t
    return th, float(best)

def temperature(proba,T):
    z=np.log(np.clip(proba,1e-12,1))/T; z-=z.max(1,keepdims=True)
    e=np.exp(z); return e/e.sum(1,keepdims=True)

def inner_tune(cats,nums,texts,y,groups):
    cv=StratifiedGroupKFold(INNER,shuffle=True,random_state=SEED+1)
    lt=np.zeros((len(y),5)); ht=np.zeros((len(y),5)); bb=np.zeros((len(y),5))
    for tr,va in cv.split(cats,y,groups):
        assert not set(groups[tr]) & set(groups[va])
        models=fit_pair(cats[tr],nums[tr],[texts[i] for i in tr],y[tr])
        p=pred_pair(models,cats[va],nums[va],[texts[i] for i in va])
        lt[va]=p["logreg_text"]; ht[va]=p["hgb_text"]
        bb[va]=0.5*p["logreg_base"]+0.5*p["hgb_base"]
    best=None
    for a in (0.0,0.25,0.5,0.75,1.0):
        for w in (0.0,0.25,0.4,0.5,0.6,0.75,1.0):
            proba=a*bb+(1-a)*(w*lt+(1-w)*ht)
            for T in (0.7,0.85,1.0,1.15,1.3,1.5,1.75,2.0):
                pt=temperature(proba,T); ll=log_loss(y,pt,labels=[0,1,2,3,4])
                if best is None or ll<best[0]: best=(float(ll),w,T,a)
    _,w,T,a=best; proba=temperature(a*bb+(1-a)*(w*lt+(1-w)*ht),T)
    th,inner_qwk=tune_thresholds(y,proba@np.arange(5))
    iso=IsotonicRegression(out_of_bounds="clip"); iso.fit(proba[:,3:].sum(1),(y>=3).astype(float))
    return {"w_base_blend":a,"w_logreg_text":w,"temperature":T,"thresholds":[round(float(x),4) for x in th],
            "inner_qwk_thresholded":round(inner_qwk,4),
            "inner_log_loss":round(best[0],4)}, iso

def main():
    data=Path(sys.argv[1]); out=Path(sys.argv[2]) if len(sys.argv)>2 else None
    rows=load_rows(data/"train.csv")
    y=np.array([int(r["AdoptionSpeed"]) for r in rows]); groups=np.array([r["RescuerID"] for r in rows])
    cats,nums,texts=build(rows)
    variants=["base_blend","logreg_text","hgb_text_svd","blend_text","blend_all","final_tuned"]
    oof={v:np.zeros((len(y),5)) for v in variants}
    final_pred=np.zeros(len(y),int); final_pslow=np.zeros(len(y)); tuning=[]
    cv=StratifiedGroupKFold(N_SPLITS,shuffle=True,random_state=SEED)
    for fold,(tr,va) in enumerate(cv.split(cats,y,groups)):
        assert not set(groups[tr]) & set(groups[va]), "rescuer leakage"
        print(f"fold {fold} inner tuning...",flush=True)
        tune,iso=inner_tune(cats[tr],nums[tr],[texts[i] for i in tr],y[tr],groups[tr])
        tuning.append(tune); print(" tune",tune,flush=True)
        models=fit_pair(cats[tr],nums[tr],[texts[i] for i in tr],y[tr])
        p=pred_pair(models,cats[va],nums[va],[texts[i] for i in va])
        oof["base_blend"][va]=0.5*p["logreg_base"]+0.5*p["hgb_base"]
        oof["logreg_text"][va]=p["logreg_text"]; oof["hgb_text_svd"][va]=p["hgb_text"]
        oof["blend_text"][va]=0.5*p["logreg_text"]+0.5*p["hgb_text"]
        oof["blend_all"][va]=0.5*oof["base_blend"][va]+0.5*oof["blend_text"][va]
        w=tune["w_logreg_text"]; a=tune["w_base_blend"]
        pf=temperature(a*oof["base_blend"][va]+(1-a)*(w*p["logreg_text"]+(1-w)*p["hgb_text"]),tune["temperature"])
        oof["final_tuned"][va]=pf
        final_pred[va]=np.digitize(pf@np.arange(5),np.array(tune["thresholds"]))
        final_pslow[va]=iso.predict(pf[:,3:].sum(1))
    results={}
    for v in variants:
        if v=="final_tuned": results[v]=score(y,oof[v],pred=final_pred,p_slow=final_pslow)
        else: results[v]=score(y,oof[v])
        fq=[]
        for tr,va in cv.split(cats,y,groups):
            pr=final_pred[va] if v=="final_tuned" else oof[v][va].argmax(1)
            fq.append(qwk(y[va],pr))
        results[v]["fold_qwk_mean"]=round(float(np.mean(fq)),4)
        results[v]["fold_qwk_sd"]=round(float(np.std(fq)),4)
        results[v]["fold_qwk"]=[round(float(x),4) for x in fq]
    pslow=final_pslow
    subgroups={}; tc=cats[:,CAT_COLS.index("Type")]; age=nums[:,NUM_COLS.index("Age")]
    for label,mask in [("dog",tc=="1"),("cat",tc=="2"),("age_le_3mo",age<=3),
                       ("age_4_12mo",(age>3)&(age<=12)),("age_gt_12mo",age>12),
                       ("no_photo",nums[:,NUM_COLS.index("PhotoAmt")]==0),
                       ("has_photo",nums[:,NUM_COLS.index("PhotoAmt")]>0),
                       ("desc_missing",nums[:,NUM_COLS.index("desc_missing")]==1),
                       ("desc_present",nums[:,NUM_COLS.index("desc_missing")]==0)]:
        if mask.sum()>50 and len(set(y[mask]>=3))==2:
            subgroups[label]={"n":int(mask.sum()),"slow_rate":round(float((y[mask]>=3).mean()),4),
              "qwk":round(qwk(y[mask],final_pred[mask]),4),
              "slow_auc":round(float(roc_auc_score((y[mask]>=3).astype(int),pslow[mask])),4)}
    cm=confusion_matrix(y,final_pred,labels=[0,1,2,3,4])
    per_class={}
    for k in range(5):
        tp=int(cm[k,k]); fp=int(cm[:,k].sum()-tp); fn=int(cm[k,:].sum()-tp)
        per_class[str(k)]={"support":int(cm[k].sum()),"precision":round(tp/max(tp+fp,1),4),
                           "recall":round(tp/max(tp+fn,1),4)}
    # aggregate text coefficients from a full-train logreg_text (generic terms only)
    tf=TextFeats().fit(texts); pre_lr=logreg_text(cats,nums,texts,y,tf); pre,lr=pre_lr
    n_pre=pre.transform(np.hstack([cats[:2],nums[:2].astype(object)])).shape[1]
    word_names=tf.word.get_feature_names_out()
    coef_slow=lr.coef_[3]+lr.coef_[4]  # slow classes vs rest direction
    wcoef=coef_slow[n_pre:n_pre+len(word_names)]
    ok=[i for i,t in enumerate(word_names) if re.fullmatch(r"[a-z][a-z ]{2,30}",t)]
    order=sorted(ok,key=lambda i:-wcoef[i])
    top_terms={"slow_leaning":[word_names[i] for i in order[:20]],
               "fast_leaning":[word_names[i] for i in order[-20:]][::-1]}
    # final test aggregates only
    test_agg=None; tp_path=data/"test.csv"
    if tp_path.exists():
        trows=load_rows(tp_path); tcats,tnums,ttexts=build(trows)
        tune,iso=inner_tune(cats,nums,texts,y,groups)
        models=fit_pair(cats,nums,texts,y); p=pred_pair(models,tcats,tnums,ttexts)
        w=tune["w_logreg_text"]; a=tune["w_base_blend"]
        base_te=0.5*p["logreg_base"]+0.5*p["hgb_base"]
        pf=temperature(a*base_te+(1-a)*(w*p["logreg_text"]+(1-w)*p["hgb_text"]),tune["temperature"])
        ps=iso.predict(pf[:,3:].sum(1)); pred=np.digitize(pf@np.arange(5),np.array(tune["thresholds"]))
        test_agg={"n":len(trows),"final_tuning_full_train":tune,
          "pred_class_share":{str(k):round(float(v),4) for k,v in enumerate(np.bincount(pred,minlength=5)/len(trows))},
          "urgency_percentiles":{str(q):round(float(np.percentile(100*ps,q)),1) for q in (10,25,50,75,90)}}
    report={"seed":SEED,"validation":"outer 5-fold StratifiedGroupKFold RescuerID (same as v2); inner 3-fold grouped for tuning",
      "n_train":int(len(y)),"n_rescuers":int(len(set(groups))),"slow_rate":round(float((y>=3).mean()),4),
      "v2_reference":{"qwk":0.3150,"slow_auc":0.6815,"slow_ece":0.0198},
      "features":{"cat":CAT_COLS,"num":NUM_COLS,"word_tfidf":"1-2gram min_df3 max4000",
                  "char_tfidf":"char_wb 3-5 min_df5 max2000","svd_components":48,
                  "sentiment_lexicons":{k:len(v) for k,v in LEX.items()}},
      "models":results,"per_fold_tuning":tuning,
      "boost_queue_lift_oof_final":boost(y,pslow),"subgroups_oof_final":subgroups,
      "confusion_matrix_oof_final":cm.tolist(),"per_class_oof_final":per_class,
      "aggregate_text_terms":top_terms,"test_aggregate_only":test_agg,
      "photo_features":"not included: no image files in PC quarantine (checked); download route needs signed-in Kaggle browser",
      "dropped":["Name","PetID","RescuerID (group only)","raw Description (features only, stays on PC)"]}
    text=json.dumps(report,indent=2)
    if out: out.write_text(text,encoding="utf-8")
    print(text)
if __name__=="__main__": main()
