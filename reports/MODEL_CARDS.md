# PawFund — model cards

## RescueTriage v1
- **Purpose:** prioritise rescue profiles for support (Radar sorting, Smart Pool priority). Never used to reject an animal or shown as an adopter-facing verdict.
- **Inputs:** 14,993 historical profiles; tabular, description text, sentiment summary, frozen MobileNetV3 image embedding (PCA 48) and 11 photo statistics.
- **Output:** continuous adoption-speed score + wait-risk signal derived from a calibrated isotonic map of the blend score to P(AdoptionSpeed ≥ 3) for demo display. The app's display value is not a causal forecast.
- **Validation:** rescuer-grouped 5-fold CV; cross-fitted blend & thresholds. See VALIDATION.md.
- **Intended use:** internal triage for PetFinder.my/shelters/rescuers; support decisions. Not for pricing, insurance, or individual adopter decisions.
- **Limitations:** observational 2019 data; adjacent-class confusion; lower group-CV QWK than shuffled estimates; distribution shift; no causal claim about better photos. Re-fit and recalibrate before real use.
- **Cost:** CPU LightGBM/Ridge, batch scoring offline, no per-call API.

## PawAppeal v1
- **Purpose:** playful photo-appeal estimate + actionable photo tip for Pawtrait Studio and rescue profile feedback.
- **Inputs:** new upload → MobileNetV3-Large embedding (ImageNet, frozen) → PCA 128 + 11 image stats; LightGBM 76.7% + Ridge 23.3%; no manual flags required.
- **Output:** estimated Pawpularity 1–100, rounded appeal band and template tip.
- **Validation:** 5-fold CV, RMSE 18.504 vs dummy mean 20.591; 9,912 photos.
- **Limitations:** page-view proxy, selection bias, wide errors at high appeal; not a welfare or adoption prediction; should not be used to reject a photo or animal.
- **Cost:** single CPU MobileNet forward pass (~0.2 s here) + two tiny tabular models; no image generation.

## GiveWise v1
- **Purpose:** choose one of four pre-approved asks (RM10/20/30/50) from visit context to improve expected gift revenue in the demo.
- **Inputs:** donor segment, channel, photo appeal, wait-risk, affinity, active sponsor match, streak, prior gifts/amount, device class, weekend, ask, interactions.
- **Model:** LogisticRegression(C=.8) × Ridge log-gift; LightGBM baseline reported; synthetic pilot 200,000 sessions; 80/20 holdout.
- **Evaluation:** calibration, gift error, DR/bootstrap, DGP oracle diagnostic. See VALIDATION.md.
- **Limitations:** trained on synthetic logs; DR CI includes zero; no field evidence; donor emotional/ethical context not modelled; don't personalise to vulnerable users; must live-test.
- **Safety/product constraints:** all four asks always available; no countdown/scarcity/dark patterns; max one sponsor match per gift; donation server-side capped in demo.

## Smart Pool allocator
- **Purpose:** allocate a simulated sponsor pool across mock campaigns with a fair floor and diminishing returns.
- **Formula:** greedy RM5 ticks maximising Σ priority × log(1 + RM/25), subject to Σ allocation = usable budget, allocation ≤ need, RM40 floor when affordable.
- **Validation:** unit tests of feasibility/monotonicity; no causal impact estimate.
- **Limitations:** priorities are illustrative, based on demo profiles; real costs must be verified. Not a payment system.

