# PawPulse

Calibrated urgency routing for overlooked shelter pets.

Live demo: https://pawpulse-9g9.pages.dev/
Demo video: https://pawpulse-9g9.pages.dev/assets/pawpulse-demo-v1.mp4
Kaggle notebook: https://www.kaggle.com/code/choucheeyang/pawpulse-mlv3
GitHub: https://github.com/CYANG90/pawpulse

PawPulse ranks pets by Urgency = 100 x P(AdoptionSpeed >= 3), using a 114 KB client-side JSON model. The demo includes a Boost Queue, Daily Rescue Quest, live Score Any Pet model, sandbox allocator ledger, completeness gate, 20% per-rescuer cap, 90/5/5 split, embedded demo video, and captions underneath the video with captions off by default.

Validation: QWK 0.3762, slow AUC 0.6903, ECE 0.0115, allocator top-10% precision 79.9% vs FIFO 50.5% and random 49.2%.

## Layout
- `demo/` static Cloudflare Pages site, model export, video and WebVTT captions
- `ml/` training/export code, report, aggregate metrics
- `notebook/` Kaggle reproduction notebook
- `docs/` submission writeup and checklist

## Data boundary
No competition data, pet photos, PetIDs, RescuerIDs, names, or descriptions are included. Training code expects the official competition data to be attached in Kaggle or supplied locally by an authorized entrant.

## Deployment
Current deployment is static-only: no D1 database and no Pages Functions. Future Workers/D1 architecture is documented as scaling path, not current state.

License: Apache-2.0.
