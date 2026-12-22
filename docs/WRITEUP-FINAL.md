# PawPulse: Calibrated Urgency Routing for Overlooked Shelter Pets

Live demo: https://pawpulse-9g9.pages.dev/ (no login; sandbox demo)
Demo video: https://pawpulse-9g9.pages.dev/assets/pawpulse-demo-v1.mp4 (2:50; also embedded on the live demo page with captions underneath, off by default)
Kaggle notebook: https://www.kaggle.com/code/choucheeyang/pawpulse-mlv3
GitHub: https://github.com/CYANG90/pawpulse

## 1. Problem and thesis

Nearly half of listed shelter pets wait more than 30 days or are not adopted within the observation window (AdoptionSpeed >= 3). These long-stay animals consume a disproportionate share of shelter food, housing, and veterinary budgets, while organic fundraising usually flows to the most photogenic puppies and kittens first.

PawPulse fixes that allocation mismatch. A calibrated, rescuer-grouped model exported as a 114 KB client-side JSON bundle assigns every listing a transparent score, Urgency = 100 x P(AdoptionSpeed >= 3), and routes attention, micro-donations, and sponsor matching toward pets most likely to be left behind. Inference runs locally in the browser: zero GPUs, zero LLM APIs, and pet description text never leaves the device.

## 2. Product and fundraising flow

The no-login demo has three connected parts. The Boost Queue ranks simulated listings by urgency. A 60-second Daily Rescue Quest unlocks a simulated RM 25 sponsor match for top-urgency pets. The Score Any Pet tab runs the real exported model on fresh intake fields and description text, so judges can test inputs the system has never seen.

Two revenue streams are designed around existing shelter behavior. Everyday donors fund itemized care milestones such as food, vaccination, and boarding. Local pet-food brands, veterinary clinics, and corporate partners fund a sponsor match pool that doubles donations for pets scoring Urgency >= 75, with brand attribution on matched receipts.

Every donation follows a visible 90/5/5 split: 90% to the shelter or rescuer care milestone, 5% to platform operations, and 5% to payment-gateway fees and fraud reserve. Intake mirrors existing PetFinder.my fields, so rescuers need no extra data entry.

Simulation disclosure: listings, sponsor allocations, checkout receipts, and the secondary donor-intent ask-sizing simulator (synthetic AUC 0.702) are sandbox illustrations. No real payments are processed, no funds are held, and no PetFinder.my pages were scraped.

## 3. Anti-gaming and trust

Tying support to predicted waiting risk creates an incentive to game the model with missing photos, blank descriptions, or flooded low-effort listings. PawPulse separates data quality from urgency with three guardrails.

First, a completeness gate requires at least one photo, a description of at least 30 characters, and known health or sterilization status before a listing can enter the Boost Queue. Incomplete listings are held back with a prompt to fix the profile. Second, no rescuer may occupy more than 20% of top-decile Boost Queue slots, preventing high-volume accounts from draining the pool. Third, production deployment would pair verified-shelter badges, itemized milestone receipts, a transparent payout ledger, edge rate limiting, and bot protection. The current static demo implements the gate, cap, sandbox ledger, and disclosures; payment and identity verification remain simulated.

## 4. Data science and validation

Training and validation use only the official competition dataset. We frame urgency as binary classification: y = 1 when AdoptionSpeed >= 3, otherwise y = 0. The live score is 100 x P(y = 1).

A common failure on this data is rescuer leakage: one shelter posts many pets with similar boilerplate and outcomes, so random cross-validation can memorize the rescuer. PawPulse uses five-fold StratifiedGroupKFold grouped by RescuerID, ensuring validation folds contain unseen rescuers. Text vectorizers and feature transforms fit inside each training fold. Blend weights, temperature, ordinal thresholds, and recalibration are tuned only on inner rescuer-grouped folds.

The model combines intake fields with word and character TF-IDF description features, TF-IDF SVD components, and English/Malay sentiment and story lexicon rates. A compact logistic export powers browser scoring.

In the Kaggle notebook reproduction run, PawPulse ML v3 reached QWK 0.3762, slow-vs-rest AUC 0.6903, and calibration ECE 0.0115. The intake-only baseline reached QWK 0.315, AUC 0.682, and ECE 0.020. Text alone was weaker than intake fields; combined features beat either. The top 10% of the boost queue contained 81.1% actually slow pets versus a 49.7% base rate.

In the guarded allocator backtest, urgency allocation at a top-10% budget selected 79.9% slow pets, versus 50.5% for first-in-first-out and 49.2% for random selection. The 20% rescuer cap did not bind in backtest: the largest rescuer share was 3.9% across 864 unique rescuers, so the fairness guardrail cost no measured performance.

Error analysis found dogs easier to rank than cats, very young pets hardest, and same-day adoption near-unpredictable from intake data. Multi-pet listings, visually distinctive animals without image features, and sparse code-switched descriptions remain failure modes. The completeness gate directly addresses the last category.

## 5. Architecture and cost

The trained model exports to a 114 KB JSON file executed directly in the browser in milliseconds. The current deployment is static-only on Cloudflare Pages: no D1 database and no Pages Functions are used today. Static asset requests are free and unlimited, client-side inference costs $0.00 per 1,000 users, and LLM API cost is $0.00 because none are used.

Future scaling could add Workers or Pages Functions for persistent allocation and D1 for a ledger. That future architecture is not claimed as current deployment. The documented scaling cliff is $5/month for Workers Paid with 10 million included requests per month if server functions become necessary. At a 5% platform allocation, $100 in monthly donations yields $5, covering one paid month while preserving the 90% shelter milestone share. Production payment rails would cost roughly 2-3% plus a fixed fee and are absorbed by the 5% gateway and reserve slice.

Illustrative economics, not measured conversion: at 1,000 active users, 2-4% donor conversion and $10-$20 average gifts imply $200-$800 gross raised against $0 current static hosting and inference cost. These estimates require a shelter pilot and A/B testing.

## 6. Limitations and production path

The historical dataset does not capture post-listing shelter updates, seasonal spikes, or walk-in traffic. Donor conversion and sponsor match rates are modeled estimates. Payment processing, shelter KYC, and persistent allocation are simulated or future work. Photo-image features are the largest untested modeling lever; the current model uses photo count metadata, not image embeddings.

Production requires no model rewrite. PawPulse can plug into PetFinder.my listing workflows and Malaysian payment rails such as FPX or DuitNow, turning a small classical model into a sustainable fundraising engine for pets who wait longest.
