# PawPulse ML v3 — Text + Inner Tuning + Calibration + Allocator

Run Dec 22, 2026 on CHIZZO's PC against quarantined starter CSVs. Data never
left the PC; this folder holds code, aggregate metrics, and exported model
coefficients only. No submission, spending, hosting, scraping, or installs.

## What changed vs v2

- Description text features, all fit inside each fold: word TF-IDF (1-2 gram,
  max 4000), char TF-IDF (char_wb 3-5, max 2000), TF-IDF SVD-48 for the tree
  model, sentiment/story lexicon rates (English + Malay terms), punctuation /
  caps / digit / phone / URL rates. Photo metadata: PhotoAmt/VideoAmt already
  in v2; no image files exist in PC quarantine (checked: 6 CSVs only), and
  Pawpularity is a separate dataset not downloaded. Photo-image features are
  the remaining blocker: they need the signed-in Kaggle browser download into
  quarantine (bulk data, CHIZZO/parent browser route).
- Inner-fold tuning: blend weights (base vs text, logreg vs HGB), temperature,
  ordinal expected-score thresholds, and isotonic slow recalibration are all
  tuned on inner 3-fold rescuer-grouped OOF inside each outer training fold.
  Nothing is tuned on the outer exam.
- Same outer exam as v2: 5-fold StratifiedGroupKFold on RescuerID, seed
  20261222, pooled OOF. Base blend reproduced v2 exactly (QWK 0.3150,
  AUC 0.6815, ECE 0.0198), confirming the exam is identical.

## Results (pooled OOF, outer exam)

| Model | QWK | QWK argmax | Slow AUC | Slow ECE | Log-loss | Fold QWK sd |
|---|---|---|---|---|---|---|
| v2 base blend | 0.3150 | 0.3150 | 0.6815 | 0.0198 | 1.3906 | 0.0103 |
| Logreg text only | 0.2461 | 0.2461 | 0.6410 | 0.0958 | 1.5401 | 0.0193 |
| HGB text SVD | 0.3075 | 0.3075 | 0.6768 | 0.0590 | 1.4756 | 0.0101 |
| Blend text 50/50 | 0.3050 | 0.3050 | 0.6788 | 0.0402 | 1.4178 | 0.0110 |
| Blend all 50/50 | 0.3199 | 0.3199 | 0.6906 | 0.0161 | 1.3757 | 0.0097 |
| **Final inner-tuned** | **0.3746** | 0.3245 | **0.6894** | **0.0061** | **1.3676** | 0.0127 |

Text alone is weaker than intake fields; text + intake is stronger than
either. Most of the QWK gain is honest ordinal thresholding (argmax wastes
the ordering), tuned inner-only. Calibration ECE improves 0.0198 -> 0.0061.

Boost queue (final urgency): top 10% 81.1% actually slow (base 49.7%),
top 20% 75.7%, top 30% 70.8%. Top-decile calibration gap 0.0094
(predicted 0.823 vs observed 0.814, allocator run).

Subgroups: dogs QWK 0.394/AUC 0.695, cats 0.328/0.672, age <=3mo
0.284/0.641 (weakest), age >12mo 0.394/0.715, no-photo 0.326/0.669.
Per-class: class 4 precision 0.538/recall 0.465; class 0 (same-day,
n=410) precision 0.062/recall 0.037 — same-day adoption is near-unpredictable
from intake data; the model honestly rarely calls it.

## Allocator backtest (real OOF, quality gate + guardrails)

Gate: PhotoAmt>=1, description>=30 chars, health known (pass rate 91.7%).
Random = mean of 100 shuffles. FIFO = dataset order.

| Budget | v2 urgency | v3 urgency | v3 + 20% rescuer cap | FIFO | Random |
|---|---|---|---|---|---|
| Top 5% slow share | 0.824 | 0.824 | 0.824 | 0.515 | 0.494 |
| Top 10% slow share | 0.795 | 0.793 | 0.793 | 0.505 | 0.492 |
| Top 20% slow share | 0.728 | 0.733 | 0.733 | 0.503 | 0.494 |

Urgency allocation roughly doubles slow-pet capture vs FIFO/random at every
budget. The 20% rescuer cap never binds in backtest (max rescuer share
3.9% at top 10%, 864 unique rescuers) — it is a guardrail against gaming,
not a performance cost. Full table: `allocator_backtest.json`.

## Live model export + parity

`model_export.json` (114 KB): real slow-vs-rest logistic coefficients —
one-hot categories, numeric scaler, TF-IDF vocab/idf/coef. Demo "Score any
pet" runs it client-side; description text never leaves the browser.
Python vs JS parity on 3 synthetic cases: identical to full float precision
(0.6903504254406224, 0.2629384043443271, 0.8597196345690659 both sides).
ONNX: not produced — onnx/skl2onnx/lightgbm are not installed on PC or VM
and installs need approval. JSON export covers the live demo; ONNX is a
packaging step if approved later.

## Demo wiring

`index.html`: boost queue sorted by urgency with featured-first badge,
Score Any Pet (real exported model), sandbox checkout + ledger with
quality-gate/cap language, cost-per-1,000 sensitivity, no login, no XP,
no LLM. JS syntax checked (node --check) and parity tested. Screenshot
approval still pending before claiming polished.

## Cost / free-tier (verify official before claiming)

Client inference $0. Secondary sources checked Dec 22, 2026 consistently
report Cloudflare free: Pages unlimited static requests/bandwidth, 500
builds/mo; Workers/Pages Functions 100k requests/day; D1 5M rows read +
100k written/day, 5 GB; Turnstile unlimited verifications. No hosting,
account, or deploy without CHIZZO approval. Production API review items
before any deploy: Turnstile secret, idempotency keys, rate limits,
input bounds, funded-target cap, rescuer ownership/auth for updates,
no real payments in sandbox.

## Reproducibility (double-check)

Two full PC runs of `train_ml_v3.py` produced byte-identical metrics
(SHA-256 0057c7806289ff390ec762c91e3f12d0f003d6cfda5c2675e12f34382d7996c0).
Script SHA-256 e32997a3111cfc67271993a08f8b914f4621c21fb66d040f3a692b425a36150b.

## Honest limits

- QWK 0.375 now sits at the low end of the 2019 strong band (~0.37-0.44)
  without photos; photo features remain the biggest untested lever.
- Variant comparison used the outer exam for reporting; the final model's
  own tuning was inner-only, but architecture choice was informed by OOF.
- Urgency predicts waiting, not donor behavior. Donor tiers/sponsor match
  remain design, labeled synthetic until real fundraising data exists.
- Thresholds vary per fold (first threshold sometimes at boundary); fold
  QWK sd 0.0127 is the honest spread.

Files: `train_ml_v3.py`, `export_and_allocator.py`, `metrics.json`,
`allocator_backtest.json`, `model_export.json`.
