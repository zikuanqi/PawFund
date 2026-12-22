# PawFund: turn a cute moment into a second chance

**Live demo:** [PUBLIC_DEMO_URL] · **Code:** [GitHub: zikuanqi/PawFund](https://github.com/zikuanqi/PawFund) · **Public notebook:** [Kaggle: pawfund-validation-notebook](https://www.kaggle.com/code/zikuanqi/pawfund-validation-notebook) · **Demo video:** [YOUTUBE_URL]

PawFund is a working digital fundraising studio for PetFinder.my, shelters and rescuers. A pet lover makes a free Pawtrait, shares it, meets a rescue pet who may wait longer, and is offered a fair, pre-approved simulated gift. Packs, a premium 4K keepsake and a transparent sponsor-pool allocator turn one visit into repeat giving.

## The problem and the hand-off

PetFinder.my has listed more than 230,000 animals and celebrated around 89,000 adoptions. But rescues still pay for food, vaccinations and vet care, often from their own pockets. A lonely “Donate Now” button does not create a moment. PawFund makes the moment: a pet photo becomes a collectible digital card, then a social loop, then a calm ask.

## The loop (all working in the demo)

1. **Pawtrait Studio.** Pick one of the demo rescue profiles or upload a pet photo. PawAppeal scores the photo; Pawsonality uses transparent templated copy (no LLM); a browser Canvas engine draws a 1080 × 1350 card in four palettes. No upload is needed to enjoy a rescue profile.
2. **Share and Packs.** Sharing earns Paws (capped at three a day); creating a Pawtrait earns 10, joining a Pack earns 5, and gifting earns 2 per simulated RM. Leaderboards, daily streaks and a simulated sponsor match pool are first-party SQLite features.
3. **Rescue Radar.** RescueTriage sorts demo profiles by estimated chance of waiting 3+ months. The app frames this as a nudge for a better photo, sharing or support — never a verdict on an animal.
4. **GiveWise.** A small model recommends one of four pre-approved asks (RM10/20/30/50) from visit context. Every option stays clickable, with no countdowns or dark patterns.
5. **Smart Pool.** A sponsor pool is allocated with a greedy concave utility (priority × log(1 + RM/25)), a RM40 fair floor and a cap at each campaign’s need. The page shows equal-split versus smart allocation.
6. **Pawtrait Plus.** A simulated RM12 unlock adds a 4K export and all palettes. Export happens client-side, so extra bytes cost nothing.

## Who pays and how money reaches the cause

Donors pay for digital gifts (RM10–50) and Pawtrait Plus (RM12); local sponsors would fund match pools. In production, PetFinder.my’s existing licensed gateway would process payments and its existing verification and disbursement process would send funds to verified shelters or rescuers (often directly to vet clinics or against receipts). The gift page would show gateway fees and a donor top-up option. **This hackathon build does not process real money.** Checkout, sponsor pools and campaign routing are simulated: the server writes a receipt and ledger entry, and 100% of each simulated gift or Plus purchase is mapped to the selected cause. No card fields are collected. Mock sponsor brands (Kopi & Kin Café, The Good Boy Bakery) are invented; their per-gift caps and pool balances are enforced in code, and no real logos or endorsements are implied. The free path, model scores, Paws, allocator and card engine are real working code. Production would still need gateway integration, receipt/tax policy and verified payout operations.

## Models and honest validation

**RescueTriage (adoption-wait).** We use the 14,993 historical labelled PetFinder.my Adoption Prediction profiles with rescuer-grouped, target-stratified 5-fold CV, so no rescuer is in both train and validation. Features: pet attributes, TF-IDF/SVD description text, sentiment summaries, a frozen MobileNetV3-Large image embedding and photo statistics. A LightGBM + TF-IDF Ridge ensemble gets **QWK 0.415** with cross-fitted ordinal thresholds (tabular baseline 0.384); a shuffled split looks better but is optimistic for unseen rescuers. It confuses adjacent wait bands most and is weak on the rare same-week class. The notebook reports the confusion matrix, per-species/age diagnostics and ablations. We use it for triage, not individual promises.

**PawAppeal (photo appeal).** From the 9,912-photo PetFinder.my Pawpularity dataset, the live upload model uses only fresh-input features: a frozen MobileNetV3-Large embedding → PCA 128 plus 11 image statistics, blended LightGBM/Ridge. Five-fold RMSE is **18.50** versus **20.59** for the dummy mean (R² .19); a flag-aware variant reaches 18.46. Errors are largest in the high-appeal tail, and the target is a page-view proxy, not welfare. The card labels the score as an estimate and pairs it with one practical photo tip.

**GiveWise (fair ask).** No donor logs exist in the starter data, so we publish a 200,000-session documented synthetic simulator (seed 2027, uniform random asks, 6% base conversion at RM25). On a 40k holdout, logistic regression with ask × context interactions plus a Ridge log-gift model is well calibrated (Brier 0.0561) and beats a LightGBM baseline. Doubly-robust off-policy estimates are **RM1.770/session**: **+10.5% versus fixed RM30** and **+2.9% versus the best fixed RM50**; 95% bootstrap intervals include zero for both. On the simulator’s known DGP the policy earns 99.9% of the oracle; that is a diagnostic, not field evidence. A live randomised pilot is required. The full report lists intervals and coefficients.

## Cost, margin and safety

One small CPU instance (~RM25/month) plus SQLite; no LLM, image-generation or paid API in the request path. At 1,000 active users/month in the base scenario, about RM1,428 in simulated funds faces RM25.36 of cost = **1.8%**. The base break-even is about 18 active users (132 in the conservative case). Pawtrait export is browser-only. Details are in `reports/unit_economics.csv` and `reports/COST_AND_SAFETY.md`.

Guardrails: CSRF tokens, a strict CSP and no third-party JavaScript; rate limits; a honeypot and minimum form dwell; a server-side amount allowlist; idempotent gifts; a per-session RM500 cap; sponsor caps; uploads ≤8 MB with magic-byte/Pillow checks, EXIF stripped, SHA-256 deduplication and random names. We never call or scrape live PetFinder.my, and nothing is a real charge. Demo pet photos are a limited, attributed historical subset — not live listings.

## Limits and next steps

The demo uses curated historical profiles, not a representative sample. Adoption labels are coarse and observational; appeal scores are noisy; the donation model is synthetic. Next: deploy on PetFinder.my’s domain, integrate real payments and verified rescue payouts, run a preregistered randomised ask pilot, and complete privacy/DPIA review. Code is MIT and documentation is CC BY 4.0; starter data remains with its owners. The build used AI coding assistance; every result was reviewed and reproduced locally.

**Try it in 30 seconds:** open the demo → pick a rescue pet → download your Pawtrait → share it or send a simulated meal.
