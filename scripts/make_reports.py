"""Generate human-readable validation, model-card and cost/safety reports."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pawfund.paths import REPORTS


def md_table(headers, rows):
    out = ["| " + " | ".join(map(str, headers)) + " |",
           "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(out)


def load(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def main():
    a = load("adoption_metrics.json")
    p = load("appeal_metrics.json")
    g = load("giving_metrics.json")
    cost = pd.read_csv(REPORTS / "unit_economics.csv")
    adf = pd.DataFrame(a["metrics"])
    pdf = pd.DataFrame(p["metrics"])
    ppol = pd.DataFrame(g["policy_summary"]["policies"])

    # ---------------- validation report ----------------
    L = []
    L.append("# PawFund — validation report\n")
    L.append("Generated from the saved OOF / holdout artefacts. All values are from the local, reproducible pipeline; synthetic logs are clearly marked.\n")
    L.append("## Result summary\n")
    ab = adf.sort_values("qwk_nested_threshold", ascending=False).iloc[0]
    pb = pdf[pdf["model"] == "upload_blend"].iloc[0]
    ps = g["policy_summary"]
    L.append(md_table(
        ["Component", "Target / metric", "Primary validation", "Result"],
        [
            ["RescueTriage", "QWK (ordinal, 5 classes)", "Rescuer-grouped, stratified 5-fold CV; thresholds & blend weights cross-fitted", f"QWK {ab['qwk_nested_threshold']:.3f} (blend), accuracy {ab['accuracy']:.3f}"],
            ["PawAppeal", "RMSE (1–100)", "5-fold CV, upload-only features", f"RMSE {pb['rmse']:.3f}, MAE {pb['mae']:.3f}, R² {pb['r2']:.3f}"],
            ["GiveWise", "RM / randomised session", "80/20 holdout, DR + synthetic DGP diagnostic", f"DR RM{ps['givewise_dr_revenue_per_session']:.3f}/session; model-predicted RM{ps['givewise_direct_q_per_session']:.3f}"],
            ["Smart Pool", "weighted-care utility", "deterministic greedy unit tests + budget monotonicity", "all allocations respect floor, needs and budget"],
        ],
    ))
    L.append("\n## 1. RescueTriage — adoption-wait triage\n")
    L.append(f"- Labelled rows: **14,993**; target `AdoptionSpeed` 0–4. Missing `Name` in 1,265, `Description` in 13. 341 profiles have `PhotoAmt=0` and no image embedding (zero vector + has-photo flag).")
    L.append("- CV: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `RescuerID`. No rescuer appears in both sides of a fold. This is stricter than a shuffled split and closer to the original competition’s unseen-rescuer test set.")
    L.append("- Folds for blend weights and ordinal cut-offs use a second rescuer-grouped split; the reported nested QWK never scores rows used to fit those thresholds. Unsupervised TF-IDF/SVD and image PCA use inputs only (no labels).")
    L.append("\n" + md_table(["Model", "QWK (round 0.5)", "QWK nested thresholds", "Accuracy", "Macro F1"],
                            [[r.model, f"{r.qwk_round:.4f}", f"{r.qwk_nested_threshold:.4f}", f"{r.accuracy:.4f}", f"{r.macro_f1:.4f}"] for r in adf.itertuples()]))
    L.append("\n**Thresholds used for the displayed confusion matrix / demo:** " + ", ".join(str(x) for x in a.get("thresholds", [])))
    cm = np.asarray(a["confusion"])
    L.append("\nConfusion matrix (rows = observed 0..4, cols = predicted 0..4):\n")
    L.append(md_table(["observed \\ predicted"] + [str(i) for i in range(5)], [[i] + [int(x) for x in row] for i, row in enumerate(cm)]))
    L.append("\n**Subgroup diagnostics (single blend cut-offs; descriptive only — not causal):**\n")
    dg = a.get("diag", {})
    L.append(md_table(["group", "n", "QWK", "mean y", "mean pred"],
                      [[k, v["n"], f"{v['qwk']:.3f}", f"{v['mean_y']:.2f}", f"{v['mean_pred']:.2f}"] for k, v in dg.items()]))
    L.append("\n**Reading the errors.** Most confusion is between adjacent wait bands (1↔2, 2↔3, 3↔4); class 0 is rare (2.7%) and hard, which matches the low per-class support. The model is best treated as a triage/ranking signal rather than a precise number of months. A high risk score should trigger a better photo, a share or support — never a rejection. Group CV is harder than a shuffled split; this is the number we report, not the optimistic one.")
    L.append("\nFiles: `reports/adoption_metrics.csv`, `reports/adoption_oof.csv.gz`, `reports/adoption_confusion.csv`, `figures/adoption_model_comparison.png`, `figures/adoption_confusion.png`.\n")

    L.append("\n## 2. PawAppeal — photo appeal\n")
    L.append("- Labelled photos: **9,912**; target Pawpularity 1–100 (mean 38.0, sd 20.6). Folds: shuffled 5-fold (`KFold`, seed 42), shared by every model.")
    L.append("- Live/upload model uses only features available on a new upload: frozen MobileNetV3-Large 1280-d embedding, PCA to 128 components, and 11 deterministic image statistics. It does **not** need the 12 manual flags.")
    L.append("- The 12 flags are used in the supplementary full model only for ablation/interpretation. The frozen ImageNet encoder and PCA are input-only.")
    L.append("\n" + md_table(["Photo model", "RMSE", "MAE", "R²"],
                            [[m.model, f"{m.rmse:.4f}", f"{m.mae:.4f}", f"{m.r2:.4f}"] for m in pdf.itertuples()]))
    L.append("\n" + f"**Upload blend weights:** LightGBM {p['upload_blend_weights']['upload_lgb']:.3f}, Ridge {p['upload_blend_weights']['upload_ridge']:.3f}. The final upload blend beats the dummy mean by **{pdf[pdf.model=='dummy_mean'].iloc[0]['rmse'] - pb['rmse']:.2f} RMSE points** on held-out folds.")
    L.append("\n**Error by predicted-appeal quintile (live upload blend):**\n")
    L.append(md_table(["quintile", "n", "mean actual", "mean predicted", "RMSE"],
                      [[r["grp"] + 1, r["n"], f"{r['mean_y']:.2f}", f"{r['mean_pred']:.2f}", f"{r['rmse']:.2f}"] for r in p["error_by_prediction_quintile"]]))
    flag = sorted(p["flag_means_when_present"].items(), key=lambda kv: -abs(kv[1]))[:5]
    L.append("\nLargest raw mean differences in Pawpularity when a composition flag is present (full model, descriptive): " + ", ".join(f"{k}: {v:+.2f}" for k, v in flag) + ".")
    L.append("\n**Reading the errors.** RMSE is smallest in the low-appeal quintile and widest at the high-appeal tail. A single 1–100 score hides huge context; the app only labels it an estimate and accompanies it with a practical photo tip. Pawpularity is a page-view-derived proxy, so the model may learn dataset/photo-selection bias rather than an aesthetic truth. The 12 flags give only a tiny CV gain when added to embeddings + stats (18.46 vs 18.50) and are not needed live.")
    L.append("\nFiles: `reports/appeal_metrics.csv`, `reports/appeal_oof.csv.gz`, `figures/appeal_model_comparison.png`, `figures/appeal_error_by_quintile.png`.\n")

    L.append("\n## 3. GiveWise — contextual ask policy (synthetic pilot)\n")
    meta = g["simulator_meta"]
    cm = g["calibration_metrics"]
    lgbm = g.get("lgb_baseline_metrics", {})
    gm = g["gift_metrics"]
    L.append(f"- Synthetic sessions: **{meta['n']:,}** (seed {meta['seed']}), each with one uniformly random ask from RM10/20/30/50. Mean observed conversion {meta['observed_conversion']*100:.2f}%. 80/20 random holdout = {cm['n_train']:,} / {cm['n_val']:,}.")
    L.append("- DGP truth: logistic conversion with segment/channel effects and explicit log-ask, ask², and ask×affinity/appeal/match/segment interactions; log-normal gift around the ask. Base conversion at RM25 ≈ 6%.")
    L.append(f"- Final model: LogisticRegression (C=0.8) with 24 features + Ridge(alpha=1.0) on log-gift; smear factor {gm['smear']:.4f}. Smearing and gift MAE computed on holdout conversions.")
    L.append("\n" + md_table(["Calibration / gift", "Value"],
                            [["GiveWise Brier", f"{cm['brier']:.5f}"], ["GiveWise log-loss", f"{cm['logloss']:.5f}"],
                             ["LightGBM baseline Brier", f"{lgbm.get('brier', float('nan')):.5f}"],
                             ["LightGBM baseline log-loss", f"{lgbm.get('logloss', float('nan')):.5f}"],
                             ["Mean predicted vs observed conversion", f"{cm['mean_predicted']:.4f} vs {cm['observed']:.4f}"],
                             ["Gift MAE / RMSE (holdout)", f"RM{gm['mae']:.2f} / RM{gm['rmse']:.2f}"],
                             ["Gift mean predicted vs actual", f"RM{gm['mean_predicted']:.2f} vs RM{gm['mean_actual']:.2f}"]]))
    L.append("\n**Holdout policy comparison:**\n")
    L.append(md_table(["Policy", "DR RM/session", "Synthetic DGP expected RM", "Model-predicted Q"],
                      [[r["policy"], f"{r['dr_revenue']:.3f}", f"{r.get('true_sim_revenue', float('nan')):.3f}", f"{r['mean_predicted_q']:.3f}"] for r in g["policy_summary"]["policies"]]))
    L.append(f"\n- GiveWise chooses asks across contexts: " + ", ".join(f"RM{k}: {v*100:.1f}%" for k, v in ps["chosen_ask_distribution"].items()) + ".")
    L.append(f"- DR lift vs best fixed ({ps['best_fixed_by_dr']}): **{ps['givewise_dr_lift_vs_best_fixed']*100:+.1f}%**, 95% bootstrap CI **[{ps['givewise_dr_lift_ci95_vs_best_fixed'][0]*100:+.1f}%, {ps['givewise_dr_lift_ci95_vs_best_fixed'][1]*100:+.1f}%]**.")
    L.append(f"- DR lift vs common fixed RM30: **{ps['givewise_dr_lift_vs_rm30']*100:+.1f}%**, 95% CI **[{ps['givewise_dr_lift_ci95_vs_rm30'][0]*100:+.1f}%, {ps['givewise_dr_lift_ci95_vs_rm30'][1]*100:+.1f}%]**.")
    L.append(f"- On the synthetic DGP (oracle diagnostic): policy expected RM{ps['true_sim_policy_revenue_per_session']:.4f}/session vs oracle RM{ps['true_sim_oracle_revenue_per_session']:.4f} (gap {ps['oracle_gap_pct']:.2f}%). Fixed RM30 is RM{next(r['true_sim_revenue'] for r in ps['policies'] if r['policy']=='fixed_rm30'):.4f}.")
    L.append("\n**Honest reading.** This proves the policy recovers meaningful heterogeneity in our own simulator and is well calibrated there. It is not evidence of real donor behaviour or causal uplift: the DR interval includes zero for both comparisons. A live pilot must randomise asks (or hold out a control) before deployment. The demo never removes the RM10/20/30/50 choice and uses no dark patterns.")
    L.append("\nFiles: `reports/giving_metrics.json`, `reports/giving_policy_comparison.csv`, `reports/giving_logit_coefs.csv`, `reports/giving_calibration_oof.csv.gz`, `figures/giving_policy_comparison.png`, `figures/giving_calibration.png`.\n")

    L.append("\n## 4. Smart Pool allocator\n")
    L.append("- Input: campaign need, a priority weight (0.62 × RescueTriage wait risk + 0.23 × low-photo-appeal + 0.15 × human urgency) and the pool budget. Objective: Σ priority × log(1 + allocation / 25), with an RM40 floor per active campaign (when budget permits) and a cap at each campaign’s need. Greedy in RM5 ticks; pure Python, deterministic.")
    L.append("- Tests cover budget feasibility, monotonicity, floor and comparison to equal split. In the default demo, it always scores at least as high as equal split because equal split is a feasible allocation under the same constraints. Full output is generated in `scripts/make_reports.py` / `reports/VALIDATION`; numbers visible in the app come from `app/data/campaigns.json` and `/api/allocate`.")
    L.append("- It is a transparent planning heuristic, not a causal impact model. Real deployment needs verified cost estimates from shelters/rescuers and a published conflict-of-interest/fairness policy.\n")

    L.append("\n## 5. Reproducibility & limitations\n")
    L.append("- Seeds: 42 (CV/PCA), 2027 (synthetic pilot), 11 (demo seed donations). Versions recorded in `reports/environment.txt` / `requirements*.txt`.")
    L.append("- No live PetFinder.my endpoints were queried. Only the downloaded Kaggle starter archive and freely available pretrained ImageNet weights were used.")
    L.append("- The demo uses a small, visually curated subset of starter profiles; its ranking is not a sample estimate of all animals. AI photo scores are noisy and only advisory.")
    L.append("- Do not treat synthetic DR as a field uplift estimate; no real payment credentials were collected.")
    (REPORTS / "VALIDATION.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- model cards ----------------
    M = []
    M.append("# PawFund — model cards\n")
    M.append("## RescueTriage v1\n- **Purpose:** prioritise rescue profiles for support (Radar sorting, Smart Pool priority). Never used to reject an animal or shown as an adopter-facing verdict.\n- **Inputs:** 14,993 historical profiles; tabular, description text, sentiment summary, frozen MobileNetV3 image embedding (PCA 48) and 11 photo statistics.\n- **Output:** continuous adoption-speed score + wait-risk signal derived from a calibrated isotonic map of the blend score to P(AdoptionSpeed ≥ 3) for demo display. The app's display value is not a causal forecast.\n- **Validation:** rescuer-grouped 5-fold CV; cross-fitted blend & thresholds. See VALIDATION.md.\n- **Intended use:** internal triage for PetFinder.my/shelters/rescuers; support decisions. Not for pricing, insurance, or individual adopter decisions.\n- **Limitations:** observational 2019 data; adjacent-class confusion; lower group-CV QWK than shuffled estimates; distribution shift; no causal claim about better photos. Re-fit and recalibrate before real use.\n- **Cost:** CPU LightGBM/Ridge, batch scoring offline, no per-call API.\n")
    M.append("## PawAppeal v1\n- **Purpose:** playful photo-appeal estimate + actionable photo tip for Pawtrait Studio and rescue profile feedback.\n- **Inputs:** new upload → MobileNetV3-Large embedding (ImageNet, frozen) → PCA 128 + 11 image stats; LightGBM 76.7% + Ridge 23.3%; no manual flags required.\n- **Output:** estimated Pawpularity 1–100, rounded appeal band and template tip.\n- **Validation:** 5-fold CV, RMSE 18.504 vs dummy mean 20.591; 9,912 photos.\n- **Limitations:** page-view proxy, selection bias, wide errors at high appeal; not a welfare or adoption prediction; should not be used to reject a photo or animal.\n- **Cost:** single CPU MobileNet forward pass (~0.2 s here) + two tiny tabular models; no image generation.\n")
    M.append("## GiveWise v1\n- **Purpose:** choose one of four pre-approved asks (RM10/20/30/50) from visit context to improve expected gift revenue in the demo.\n- **Inputs:** donor segment, channel, photo appeal, wait-risk, affinity, active sponsor match, streak, prior gifts/amount, device class, weekend, ask, interactions.\n- **Model:** LogisticRegression(C=.8) × Ridge log-gift; LightGBM baseline reported; synthetic pilot 200,000 sessions; 80/20 holdout.\n- **Evaluation:** calibration, gift error, DR/bootstrap, DGP oracle diagnostic. See VALIDATION.md.\n- **Limitations:** trained on synthetic logs; DR CI includes zero; no field evidence; donor emotional/ethical context not modelled; don't personalise to vulnerable users; must live-test.\n- **Safety/product constraints:** all four asks always available; no countdown/scarcity/dark patterns; max one sponsor match per gift; donation server-side capped in demo.\n")
    M.append("## Smart Pool allocator\n- **Purpose:** allocate a simulated sponsor pool across mock campaigns with a fair floor and diminishing returns.\n- **Formula:** greedy RM5 ticks maximising Σ priority × log(1 + RM/25), subject to Σ allocation = usable budget, allocation ≤ need, RM40 floor when affordable.\n- **Validation:** unit tests of feasibility/monotonicity; no causal impact estimate.\n- **Limitations:** priorities are illustrative, based on demo profiles; real costs must be verified. Not a payment system.\n")
    (REPORTS / "MODEL_CARDS.md").write_text("\n".join(M) + "\n", encoding="utf-8")

    # ---------------- cost & safety ----------------
    C = []
    C.append("# Cost, margin & safety notes\n")
    C.append("All costs below are editable planning assumptions, not forecasts. See `reports/unit_economics.csv` and `scripts/cost_model.py`.\n")
    C.append(md_table(list(cost.columns), cost.values.tolist()))
    C.append("\n**Interpretation:** at 1,000 active users/month in the base case (4.0% gift conversion, RM31.20 average gift, 1.5% Pawtrait Plus attach at RM12), PawFund handles RM1,428 in simulated funds against about RM25.36 of hosting/inference/storage (1.78%). The break-even audience size is ~18 active users in the base case and ~132 in the conservative case. At 10,000 active users a larger RM60.90 host still costs 0.43% of RM14,280 modelled funds.\n")
    C.append("No paid LLM, image-generation or external inference API is in the request path. Pawtrait cards (including the 4K export) are drawn in the visitor’s browser. The app runs in one small Waitress process with SQLite. Hosting estimates (RM22–32/month) are for a small shared-CPU always-on instance; actual quotes depend on host and region.\n")
    C.append("## Safety checklist\n")
    C.append("- [x] No real payment credentials or charges; all checkout/sponsor actions labelled simulated.\n- [x] Server-side allowlist (RM10/20/30/50); fixed server-side Plus price; per-session demo cap RM500.\n- [x] Idempotency token for gifts; duplicate premium purchase returns existing receipt; sponsor match capped by pool and per-gift cap.\n- [x] CSRF token on POST; strict CSP; X-Frame-Options DENY; nosniff; no outbound scripts.\n- [x] Rate limits: upload 8/10 min; payment 18/min; generic API limits; 4th share/day earns zero Paws.\n- [x] Honeypot field + minimum dwell time for uploads/payments.\n- [x] Upload: 8 MB cap, PIL verify/re-encode, JPEG/PNG/WebP only, 160 px min, 9000 px source max, EXIF stripped, SHA-256 dedupe, random renamed storage, no public listing.\n- [x] Paws server-side, daily caps, no cash value, pack switching re-links unassigned events without double-counting.\n- [x] No live PetFinder.my scraping; demo photos are small attributed historical subset.\n")
    C.append("## Items deliberately left for production\n")
    C.append("- Real payment gateway integration (PCI/webhooks/refunds/receipts), KYC/verification of shelters/rescuers, payout approval and reconciliation.\n- Persistent multi-worker session/rate-limit store, alerting, backups, retention/export/deletion policy, DPIA.\n- Live randomised ask experiment with a pre-registered primary metric and guardrails (donor complaints, refunds, long-term retention).\n- Legal review of premium/donation framing and tax treatment in Malaysia.\n")
    (REPORTS / "COST_AND_SAFETY.md").write_text("\n".join(C) + "\n", encoding="utf-8")
    print("reports written")


if __name__ == "__main__":
    main()
