"""Train GiveWise: contextual ask policy from documented synthetic pilot logs.

Why a logistic + Ridge final model?
  * the benchmark simulator is a transparent logistic data-generating process;
  * a small interaction model recovers its price sensitivity far better than a
    generic tree ensemble with only 200k rows, and is easier to explain;
  * a LightGBM baseline is still reported for comparison.

Validation is explicit about what is synthetic:
  * 80/20 session holdout, recording the random logging propensity (1/4);
  * doubly-robust off-policy estimates with bootstrap intervals;
  * synthetic-DGP expected revenue is reported as an oracle diagnostic only.
  * No result here is evidence of real-donor uplift; a live randomised pilot is
    required before optimising asks in production.
"""

from __future__ import annotations

import json
import time
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, mean_squared_error

from pawfund.giving_features import GIVING_LOGIT_FEATURES, add_policy_features
from pawfund.paths import MODELS, PROCESSED, REPORTS
from pawfund.synthetic import (
    ASK_GRID, CHANNELS, CHANNEL_EFFECT, ELASTICITY, GIFT_SIGMA, SEGMENTS, SEG_EFFECT,
    GIVING_FEATURES, add_encoded_features, simulate_sessions, true_expected_revenue,
)

warnings.filterwarnings("ignore")
SEED = 2027
N_SESSIONS = 200000


def lgb_frame(df: pd.DataFrame, ask) -> pd.DataFrame:
    X = add_encoded_features(df, ask)
    X["segment_code"] = pd.Categorical(X["segment_code"], categories=list(range(len(SEGMENTS))))
    X["channel_code"] = pd.Categorical(X["channel_code"], categories=list(range(len(CHANNELS))))
    return X[GIVING_FEATURES]


def main():
    t0 = time.time()
    PROCESSED.mkdir(exist_ok=True, parents=True)
    log, meta = simulate_sessions(N_SESSIONS, seed=SEED)
    log.to_csv(PROCESSED / "donations_synthetic.csv.gz", index=False)
    rng = np.random.default_rng(SEED + 5)
    perm = rng.permutation(len(log))
    cut = int(0.8 * len(log))
    train = log.iloc[perm[:cut]].reset_index(drop=True)
    val = log.iloc[perm[cut:]].reset_index(drop=True)
    print("sessions", len(log), "train", len(train), "val", len(val),
          "observed conversion", round(float(log.converted.mean()), 4), flush=True)

    ytr, yva = train["converted"].values, val["converted"].values
    # ---------- LightGBM baseline (comparison only) ----------
    lgb_clf = lgb.LGBMClassifier(
        objective="binary", n_estimators=500, learning_rate=0.04, num_leaves=31,
        min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=5.0, random_state=SEED, n_jobs=16, verbose=-1,
    )
    lgb_clf.fit(lgb_frame(train, train["ask"].values), ytr)
    p_lgb = lgb_clf.predict_proba(lgb_frame(val, val["ask"].values))[:, 1]
    lgb_metrics = {
        "brier": float(brier_score_loss(yva, p_lgb)),
        "logloss": float(log_loss(yva, p_lgb)),
        "mean_predicted": float(p_lgb.mean()),
        "observed": float(yva.mean()),
    }
    print("LGBM baseline", lgb_metrics, flush=True)

    # ---------- final GiveWise model: interaction logistic + Ridge log-gift ----------
    Xtr = add_policy_features(train, train["ask"].values)
    Xva = add_policy_features(val, val["ask"].values)
    clf = LogisticRegression(C=0.8, max_iter=1500, solver="lbfgs")
    clf.fit(Xtr, ytr)
    p_cal = clf.predict_proba(Xva)[:, 1]
    calib_metrics = {
        "brier": float(brier_score_loss(yva, p_cal)),
        "logloss": float(log_loss(yva, p_cal)),
        "mean_predicted": float(p_cal.mean()),
        "observed": float(yva.mean()),
        "n_train": int(len(train)), "n_val": int(len(val)),
    }
    print("Logistic", calib_metrics, flush=True)

    conv_tr = train[train.converted == 1].reset_index(drop=True)
    Xg = add_policy_features(conv_tr, conv_tr["ask"].values)
    ylog = np.log(conv_tr["gift"].values)
    gift_model = Ridge(alpha=1.0).fit(Xg, ylog)
    smear = float(np.mean(np.exp(ylog - gift_model.predict(Xg))))
    conv_va = val[val.converted == 1].reset_index(drop=True)
    pg = np.exp(gift_model.predict(add_policy_features(conv_va, conv_va["ask"].values))) * smear
    gift_metrics = {
        "n_train_converted": int(len(conv_tr)), "n_val_converted": int(len(conv_va)),
        "mae": float(mean_absolute_error(conv_va["gift"].values, pg)),
        "rmse": float(mean_squared_error(conv_va["gift"].values, pg) ** 0.5),
        "smear": smear, "mean_actual": float(conv_va["gift"].mean()),
        "mean_predicted": float(pg.mean()),
    }
    print("Gift model", gift_metrics, flush=True)

    # ---------- policy evaluation ----------
    Q = np.zeros((len(val), len(ASK_GRID)), dtype=float)
    for j, ask in enumerate(ASK_GRID):
        Xa = add_policy_features(val, ask)
        Q[:, j] = clf.predict_proba(Xa)[:, 1] * np.exp(gift_model.predict(Xa)) * smear
    assigned_idx = np.argmin(np.abs(val["ask"].values[:, None] - ASK_GRID[None, :]), axis=1)
    pi_idx = Q.argmax(axis=1)
    reward = val["revenue"].values.astype(float)
    prop = val["propensity"].values.astype(float)
    q_obs = Q[np.arange(len(val)), assigned_idx]
    q_pi = Q[np.arange(len(val)), pi_idx]
    dr = q_pi + (pi_idx == assigned_idx) * (reward - q_obs) / prop

    policy_rows = []
    for j, ask in enumerate(ASK_GRID):
        policy_rows.append({
            "policy": f"fixed_rm{int(ask)}", "type": "fixed",
            "mean_predicted_q": float(Q[:, j].mean()),
            "dr_revenue": float(np.mean(Q[:, j] + (j == assigned_idx) * (reward - q_obs) / prop)),
            "direct_q_on_policy": float(Q[:, j].mean()),
        })
    policy_rows.append({
        "policy": "givewise_contextual", "type": "contextual",
        "mean_predicted_q": float(Q.max(axis=1).mean()),
        "dr_revenue": float(dr.mean()), "direct_q_on_policy": float(q_pi.mean()),
    })
    intercept = float(meta["intercept"])
    true_rev = np.column_stack([true_expected_revenue(val, a, intercept) for a in ASK_GRID])
    for j, ask in enumerate(ASK_GRID):
        policy_rows[j]["true_sim_revenue"] = float(true_rev[:, j].mean())
    policy_rows[-1]["true_sim_revenue"] = float(true_rev.max(axis=1).mean())
    chosen_true = float(true_rev[np.arange(len(val)), pi_idx].mean())
    oracle_true = float(true_rev.max(axis=1).mean())
    policy_rows[-1]["true_sim_revenue"] = chosen_true

    def bootstrap_diff(a, b, nboot=1000):
        rg = np.random.default_rng(123)
        vals = np.empty(nboot)
        for k in range(nboot):
            ii = rg.integers(0, len(a), len(a))
            vals[k] = a[ii].mean() - b[ii].mean()
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    fixed_dr = {int(a): Q[:, j] + (j == assigned_idx) * (reward - q_obs) / prop for j, a in enumerate(ASK_GRID)}
    best_fixed_ask = max(fixed_dr, key=lambda a: fixed_dr[a].mean())
    lift_best = float(dr.mean() / fixed_dr[best_fixed_ask].mean() - 1)
    lift_best_ci = bootstrap_diff(dr, fixed_dr[best_fixed_ask])
    lift_30 = float(dr.mean() / fixed_dr[30].mean() - 1)
    lift_30_ci = bootstrap_diff(dr, fixed_dr[30])
    chosen_ask_dist = {str(int(ASK_GRID[j])): float((pi_idx == j).mean()) for j in range(len(ASK_GRID))}
    policy_summary = {
        "policies": policy_rows,
        "best_fixed_by_dr": f"fixed_rm{best_fixed_ask}",
        "givewise_dr_revenue_per_session": float(dr.mean()),
        "givewise_dr_lift_vs_best_fixed": lift_best,
        "givewise_dr_lift_ci95_vs_best_fixed": lift_best_ci,
        "givewise_dr_lift_vs_rm30": lift_30,
        "givewise_dr_lift_ci95_vs_rm30": lift_30_ci,
        "givewise_direct_q_per_session": float(q_pi.mean()),
        "givewise_dr_per_1000_sessions": float(dr.mean() * 1000),
        "best_fixed_dr_per_1000_sessions": float(fixed_dr[best_fixed_ask].mean() * 1000),
        "chosen_ask_distribution": chosen_ask_dist,
        "true_sim_policy_revenue_per_session": chosen_true,
        "true_sim_oracle_revenue_per_session": oracle_true,
        "oracle_gap_pct": float((oracle_true - chosen_true) / oracle_true * 100),
        "bootstrap_resamples": 1000,
        "note": "DR assumes correct logging propensities (uniform 1/4 by design in synthetic logs). This is a decision benchmark, not field evidence.",
    }
    print(json.dumps(policy_summary, indent=2)[:3500], flush=True)

    # ---------- save artefacts ----------
    joblib.dump({
        "type": "logistic_ridge", "classifier": clf, "gift_model": gift_model,
        "smear": smear, "feature_order": GIVING_LOGIT_FEATURES,
        "lgb_baseline": lgb_clf,
    }, MODELS / "giving_models.joblib")
    coefs = pd.DataFrame({"feature": GIVING_LOGIT_FEATURES, "conversion_coef": clf.coef_[0],
                          "gift_log_coef": gift_model.coef_})
    coefs.to_csv(REPORTS / "giving_logit_coefs.csv", index=False)
    spec = {
        "model_type": "logistic_ridge",
        "features": GIVING_LOGIT_FEATURES, "segments": SEGMENTS, "channels": CHANNELS,
        "ask_grid": ASK_GRID.tolist(), "smear": smear, "intercept_sim_only": intercept,
        "segment_effect": SEG_EFFECT.tolist(), "channel_effect": CHANNEL_EFFECT.tolist(),
        "elasticity": ELASTICITY.tolist(), "gift_sigma": GIFT_SIGMA,
        "policy_summary": policy_summary,
        "calibration_metrics": calib_metrics,
        "lgb_baseline_metrics": lgb_metrics,
        "gift_metrics": gift_metrics,
        "simulator_meta": meta,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (MODELS / "giving_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    (REPORTS / "giving_metrics.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    pd.DataFrame(policy_rows).to_csv(REPORTS / "giving_policy_comparison.csv", index=False)
    pd.DataFrame({"y": yva, "p_logit": p_cal, "p_lgb": p_lgb}).to_csv(
        REPORTS / "giving_calibration_oof.csv.gz", index=False)
    pd.DataFrame({"ask": ASK_GRID[pi_idx], "q": q_pi, "dr_contrib": dr}).to_csv(
        REPORTS / "giving_val_policy.csv.gz", index=False)
    print("saved giving artefacts", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
