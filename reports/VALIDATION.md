# PawFund — validation report

Generated from the saved OOF / holdout artefacts. All values are from the local, reproducible pipeline; synthetic logs are clearly marked.

## Result summary

| Component | Target / metric | Primary validation | Result |
| --- | --- | --- | --- |
| RescueTriage | QWK (ordinal, 5 classes) | Rescuer-grouped, stratified 5-fold CV; thresholds & blend weights cross-fitted | QWK 0.415 (blend), accuracy 0.378 |
| PawAppeal | RMSE (1–100) | 5-fold CV, upload-only features | RMSE 18.504, MAE 13.643, R² 0.192 |
| GiveWise | RM / randomised session | 80/20 holdout, DR + synthetic DGP diagnostic | DR RM1.770/session; model-predicted RM1.838 |
| Smart Pool | weighted-care utility | deterministic greedy unit tests + budget monotonicity | all allocations respect floor, needs and budget |

## 1. RescueTriage — adoption-wait triage

- Labelled rows: **14,993**; target `AdoptionSpeed` 0–4. Missing `Name` in 1,265, `Description` in 13. 341 profiles have `PhotoAmt=0` and no image embedding (zero vector + has-photo flag).
- CV: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `RescuerID`. No rescuer appears in both sides of a fold. This is stricter than a shuffled split and closer to the original competition’s unseen-rescuer test set.
- Folds for blend weights and ordinal cut-offs use a second rescuer-grouped split; the reported nested QWK never scores rows used to fit those thresholds. Unsupervised TF-IDF/SVD and image PCA use inputs only (no labels).

| Model | QWK (round 0.5) | QWK nested thresholds | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- |
| lgb_tabular | 0.2930 | 0.3838 | 0.3462 | 0.3012 |
| lgb_tab_text | 0.2811 | 0.3719 | 0.3334 | 0.2847 |
| lgb_full | 0.3115 | 0.4025 | 0.3604 | 0.3044 |
| ridge_text | 0.1078 | 0.1707 | 0.2877 | 0.2325 |
| multiclass_expected | 0.3364 | 0.4083 | 0.3774 | 0.3172 |
| blend_crossfit | 0.3190 | 0.4150 | 0.3780 | 0.3138 |

**Thresholds used for the displayed confusion matrix / demo:** 1.4944, 2.0219, 2.4979, 2.9271

Confusion matrix (rows = observed 0..4, cols = predicted 0..4):

| observed \ predicted | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| 0 | 18 | 123 | 147 | 64 | 58 |
| 1 | 67 | 949 | 1267 | 548 | 259 |
| 2 | 46 | 850 | 1632 | 902 | 607 |
| 3 | 16 | 513 | 1210 | 867 | 653 |
| 4 | 5 | 175 | 742 | 1073 | 2202 |

**Subgroup diagnostics (single blend cut-offs; descriptive only — not causal):**

| group | n | QWK | mean y | mean pred |
| --- | --- | --- | --- | --- |
| dog | 8132 | 0.426 | 2.62 | 2.69 |
| cat | 6861 | 0.394 | 2.40 | 2.37 |
| baby | 5986 | 0.326 | 2.24 | 2.02 |
| young | 5258 | 0.362 | 2.64 | 2.79 |
| adult | 2374 | 0.412 | 2.84 | 3.14 |
| senior | 1375 | 0.452 | 2.72 | 2.81 |

**Reading the errors.** Most confusion is between adjacent wait bands (1↔2, 2↔3, 3↔4); class 0 is rare (2.7%) and hard, which matches the low per-class support. The model is best treated as a triage/ranking signal rather than a precise number of months. A high risk score should trigger a better photo, a share or support — never a rejection. Group CV is harder than a shuffled split; this is the number we report, not the optimistic one.

Files: `reports/adoption_metrics.csv`, `reports/adoption_oof.csv.gz`, `reports/adoption_confusion.csv`, `figures/adoption_model_comparison.png`, `figures/adoption_confusion.png`.


## 2. PawAppeal — photo appeal

- Labelled photos: **9,912**; target Pawpularity 1–100 (mean 38.0, sd 20.6). Folds: shuffled 5-fold (`KFold`, seed 42), shared by every model.
- Live/upload model uses only features available on a new upload: frozen MobileNetV3-Large 1280-d embedding, PCA to 128 components, and 11 deterministic image statistics. It does **not** need the 12 manual flags.
- The 12 flags are used in the supplementary full model only for ablation/interpretation. The frozen ImageNet encoder and PCA are input-only.

| Photo model | RMSE | MAE | R² |
| --- | --- | --- | --- |
| full_blend | 18.4622 | 13.5917 | 0.1961 |
| upload_blend | 18.5043 | 13.6429 | 0.1924 |
| full_lgb | 18.5904 | 13.7010 | 0.1849 |
| upload_lgb | 18.5986 | 13.7268 | 0.1842 |
| upload_ridge | 19.5065 | 14.6108 | 0.1026 |
| full_ridge | 19.5132 | 14.6149 | 0.1019 |
| dummy_mean | 20.5910 | 15.4259 | 0.0000 |
| flags_only_lgb | 20.6161 | 15.4327 | -0.0024 |
| flags_stats_lgb | 21.1077 | 15.8949 | -0.0508 |

**Upload blend weights:** LightGBM 0.767, Ridge 0.233. The final upload blend beats the dummy mean by **2.09 RMSE points** on held-out folds.

**Error by predicted-appeal quintile (live upload blend):**

| quintile | n | mean actual | mean predicted | RMSE |
| --- | --- | --- | --- | --- |
| 1 | 1983 | 28.66 | 27.33 | 12.79 |
| 2 | 1982 | 32.54 | 32.60 | 14.93 |
| 3 | 1982 | 35.62 | 36.45 | 16.91 |
| 4 | 1982 | 40.95 | 41.32 | 19.93 |
| 5 | 1983 | 52.43 | 52.58 | 25.34 |

Largest raw mean differences in Pawpularity when a composition flag is present (full model, descriptive): Blur: -1.89, Subject_Focus: -1.24, Accessory: +1.09, Group: +1.01, Face: +0.56.

**Reading the errors.** RMSE is smallest in the low-appeal quintile and widest at the high-appeal tail. A single 1–100 score hides huge context; the app only labels it an estimate and accompanies it with a practical photo tip. Pawpularity is a page-view-derived proxy, so the model may learn dataset/photo-selection bias rather than an aesthetic truth. The 12 flags give only a tiny CV gain when added to embeddings + stats (18.46 vs 18.50) and are not needed live.

Files: `reports/appeal_metrics.csv`, `reports/appeal_oof.csv.gz`, `figures/appeal_model_comparison.png`, `figures/appeal_error_by_quintile.png`.


## 3. GiveWise — contextual ask policy (synthetic pilot)

- Synthetic sessions: **200,000** (seed 2027), each with one uniformly random ask from RM10/20/30/50. Mean observed conversion 6.20%. 80/20 random holdout = 160,000 / 40,000.
- DGP truth: logistic conversion with segment/channel effects and explicit log-ask, ask², and ask×affinity/appeal/match/segment interactions; log-normal gift around the ask. Base conversion at RM25 ≈ 6%.
- Final model: LogisticRegression (C=0.8) with 24 features + Ridge(alpha=1.0) on log-gift; smear factor 1.0168. Smearing and gift MAE computed on holdout conversions.

| Calibration / gift | Value |
| --- | --- |
| GiveWise Brier | 0.05605 |
| GiveWise log-loss | 0.21825 |
| LightGBM baseline Brier | 0.05646 |
| LightGBM baseline log-loss | 0.22071 |
| Mean predicted vs observed conversion | 0.0617 vs 0.0614 |
| Gift MAE / RMSE (holdout) | RM3.44 / RM5.10 |
| Gift mean predicted vs actual | RM23.65 vs RM23.79 |

**Holdout policy comparison:**

| Policy | DR RM/session | Synthetic DGP expected RM | Model-predicted Q |
| --- | --- | --- | --- |
| fixed_rm10 | 1.016 | 0.985 | 0.987 |
| fixed_rm20 | 1.508 | 1.460 | 1.465 |
| fixed_rm30 | 1.602 | 1.688 | 1.683 |
| fixed_rm50 | 1.720 | 1.846 | 1.808 |
| givewise_contextual | 1.770 | 1.870 | 1.838 |

- GiveWise chooses asks across contexts: RM10: 0.0%, RM20: 4.7%, RM30: 47.3%, RM50: 48.1%.
- DR lift vs best fixed (fixed_rm50): **+2.9%**, 95% bootstrap CI **[-8.3%, +18.1%]**.
- DR lift vs common fixed RM30: **+10.5%**, 95% CI **[-2.5%, +36.4%]**.
- On the synthetic DGP (oracle diagnostic): policy expected RM1.8697/session vs oracle RM1.8715 (gap 0.09%). Fixed RM30 is RM1.6880.

**Honest reading.** This proves the policy recovers meaningful heterogeneity in our own simulator and is well calibrated there. It is not evidence of real donor behaviour or causal uplift: the DR interval includes zero for both comparisons. A live pilot must randomise asks (or hold out a control) before deployment. The demo never removes the RM10/20/30/50 choice and uses no dark patterns.

Files: `reports/giving_metrics.json`, `reports/giving_policy_comparison.csv`, `reports/giving_logit_coefs.csv`, `reports/giving_calibration_oof.csv.gz`, `figures/giving_policy_comparison.png`, `figures/giving_calibration.png`.


## 4. Smart Pool allocator

- Input: campaign need, a priority weight (0.62 × RescueTriage wait risk + 0.23 × low-photo-appeal + 0.15 × human urgency) and the pool budget. Objective: Σ priority × log(1 + allocation / 25), with an RM40 floor per active campaign (when budget permits) and a cap at each campaign’s need. Greedy in RM5 ticks; pure Python, deterministic.
- Tests cover budget feasibility, monotonicity, floor and comparison to equal split. In the default demo, it always scores at least as high as equal split because equal split is a feasible allocation under the same constraints. Full output is generated in `scripts/make_reports.py` / `reports/VALIDATION`; numbers visible in the app come from `app/data/campaigns.json` and `/api/allocate`.
- It is a transparent planning heuristic, not a causal impact model. Real deployment needs verified cost estimates from shelters/rescuers and a published conflict-of-interest/fairness policy.


## 5. Reproducibility & limitations

- Seeds: 42 (CV/PCA), 2027 (synthetic pilot), 11 (demo seed donations). Versions recorded in `reports/environment.txt` / `requirements*.txt`.
- No live PetFinder.my endpoints were queried. Only the downloaded Kaggle starter archive and freely available pretrained ImageNet weights were used.
- The demo uses a small, visually curated subset of starter profiles; its ranking is not a sample estimate of all animals. AI photo scores are noisy and only advisory.
- Do not treat synthetic DR as a field uplift estimate; no real payment credentials were collected.
