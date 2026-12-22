"""Train PawAppeal: photo-appeal (Pawpularity) models for rescuers' photos.

Two complementary specifications are evaluated:
  * upload: frozen MobileNetV3-Large embedding PCA + cheap image statistics.
    This is what the live app can compute for any fresh 8 MB upload.
  * full: upload + the 12 composition flags from the Pawpularity starter set.
    Reported for completeness; flags are not available for a brand-new photo.
"""

from __future__ import annotations

import json
import time
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from pawfund.image_features import STAT_NAMES
from pawfund.paths import MODELS, PROCESSED, REPORTS

warnings.filterwarnings("ignore")
SEED = 42
NF = 5
FLAGS = ["Subject_Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage",
         "Human", "Occlusion", "Info", "Blur"]

LGB_PARAMS = dict(
    objective="regression", n_estimators=1200, learning_rate=0.025, num_leaves=31,
    min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
    reg_alpha=0.5, reg_lambda=4.0, random_state=SEED, n_jobs=16, verbose=-1,
)


def rmse(y, p):
    return float(mean_squared_error(y, p) ** 0.5)


def cv_lgb(X, y, params, seed=SEED):
    oof = np.zeros(len(y))
    kf = KFold(n_splits=NF, shuffle=True, random_state=seed)
    for fold, (tr, va) in enumerate(kf.split(X)):
        m = lgb.LGBMRegressor(**dict(params, random_state=seed + fold))
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict(X.iloc[va])
        print(f"  fold {fold + 1}/{NF}: RMSE {rmse(y[va], oof[va]):.4f}", flush=True)
    return oof


def cv_ridge(X, y, alpha=30.0):
    oof = np.zeros(len(y))
    kf = KFold(n_splits=NF, shuffle=True, random_state=SEED)
    for tr, va in kf.split(X):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X.iloc[tr])
        Xva = sc.transform(X.iloc[va])
        m = Ridge(alpha=alpha).fit(Xtr, y[tr])
        oof[va] = m.predict(Xva)
    return oof


def fit_blend(y, preds):
    """Non-negative linear blend with weights summing to one."""
    from scipy.optimize import minimize

    P = np.column_stack(preds)
    n = P.shape[1]
    res = minimize(
        lambda w: rmse(y, P @ w), np.ones(n) / n, method="SLSQP",
        bounds=[(0, 1)] * n, constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
    )
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def main():
    t0 = time.time()
    df = pd.read_csv(PROCESSED / "pawpularity_features.csv.gz")
    y = df["Pawpularity"].values.astype(float)
    stats = pd.read_csv(PROCESSED / "stats_pawpularity.csv.gz")
    if len(stats) == len(df):
        df[STAT_NAMES] = stats.values
    else:
        raise ValueError("stats rows do not match")
    Z = np.load(PROCESSED / "embeddings_pawpularity.npy").astype(np.float32)
    if Z.shape[0] != len(df):
        raise ValueError("embedding rows do not match")
    pca = PCA(n_components=128, random_state=SEED)
    Zp = pca.fit_transform(Z).astype(np.float32)
    pc_cols = [f"pc_{i:03d}" for i in range(Zp.shape[1])]
    for i, c in enumerate(pc_cols):
        df[c] = Zp[:, i]
    print("pca variance", float(pca.explained_variance_ratio_.sum()), flush=True)

    flag_corr = {c: float(np.corrcoef(df[c], y)[0, 1]) for c in FLAGS}
    flag_means = {c: float(y[df[c] == 1].mean() - y[df[c] == 0].mean()) for c in FLAGS}

    X_flags = df[FLAGS + STAT_NAMES].copy()
    X_upload = df[STAT_NAMES + pc_cols].copy()
    X_full = df[FLAGS + STAT_NAMES + pc_cols].copy()

    # Baselines
    base = {"dummy_mean": np.full(len(y), y.mean()), "flags_only_lgb": cv_lgb(df[FLAGS].copy(), y, dict(LGB_PARAMS, n_estimators=600))}
    print("flags only", rmse(y, base["flags_only_lgb"]), flush=True)
    oof = {}
    print("flags+stats lgb", flush=True)
    oof["flags_stats_lgb"] = cv_lgb(X_flags, y, dict(LGB_PARAMS, n_estimators=900))
    print("upload lgb", flush=True)
    oof["upload_lgb"] = cv_lgb(X_upload, y, LGB_PARAMS)
    print("upload ridge on raw embeddings", flush=True)
    # Ridge on raw embeddings + stats, standardized, is a useful contrasting base.
    X_raw = pd.DataFrame(np.hstack([Z, stats.values]), columns=[f"z{i}" for i in range(Z.shape[1])] + STAT_NAMES)
    oof["upload_ridge"] = cv_ridge(X_raw, y, alpha=400.0)
    print("full lgb", flush=True)
    oof["full_lgb"] = cv_lgb(X_full, y, LGB_PARAMS)
    oof["full_ridge"] = cv_ridge(pd.DataFrame(np.hstack([Z, df[FLAGS].values, stats.values])), y, alpha=400.0)

    up_names = ["upload_lgb", "upload_ridge"]
    up_w = fit_blend(y, [oof[n] for n in up_names])
    oof["upload_blend"] = np.column_stack([oof[n] for n in up_names]) @ up_w
    full_names = ["full_lgb", "full_ridge", "upload_lgb"]
    full_w = fit_blend(y, [oof[n] for n in full_names])
    oof["full_blend"] = np.column_stack([oof[n] for n in full_names]) @ full_w

    rows = []
    all_preds = dict(base, **oof)
    for n, p in all_preds.items():
        rows.append({"model": n, "rmse": rmse(y, p), "mae": float(mean_absolute_error(y, p)),
                     "r2": float(r2_score(y, p))})
    metrics = pd.DataFrame(rows).sort_values("rmse")
    metrics.to_csv(REPORTS / "appeal_metrics.csv", index=False)
    print(metrics.round(4).to_string(index=False), flush=True)

    # error analysis by score band (using the chosen upload blend).
    chosen = oof["upload_blend"]
    qedges = np.quantile(chosen, [0, .2, .4, .6, .8, 1.0])
    grp = np.searchsorted(qedges[1:-1], chosen, side="right")
    ep = pd.DataFrame({"y": y, "pred": chosen, "grp": grp})
    err = ep.groupby("grp").agg(
        n=("y", "size"), mean_y=("y", "mean"), mean_pred=("pred", "mean"),
    )
    err["rmse"] = [rmse(g["y"].values, g["pred"].values) for _, g in ep.groupby("grp")]
    err.to_csv(REPORTS / "appeal_error_by_quintile.csv")

    # final full-data artefacts for the live app (upload-only features)
    final_lgb = lgb.LGBMRegressor(**LGB_PARAMS)
    final_lgb.fit(X_upload, y)
    upload_ridge_ok = False
    try:
        sc = StandardScaler().fit(X_raw)
        final_ridge = Ridge(alpha=400.0).fit(sc.transform(X_raw), y)
        joblib.dump({"scaler": sc, "model": final_ridge}, MODELS / "appeal_upload_ridge.joblib")
        upload_ridge_ok = True
    except Exception as e:
        print("ridge final skipped", e)
    joblib.dump(final_lgb, MODELS / "appeal_upload_lgb.joblib")
    joblib.dump({"pca": pca, "stats": STAT_NAMES, "pc_cols": pc_cols,
                 "blend_weights": dict(zip(up_names, up_w.tolist()))}, MODELS / "appeal_upload_preprocess.joblib")
    # final full model for flag-aware batch tooling
    final_full = lgb.LGBMRegressor(**LGB_PARAMS).fit(X_full, y)
    joblib.dump(final_full, MODELS / "appeal_full_lgb.joblib")

    out = {
        "metrics": metrics.to_dict(orient="records"),
        "upload_blend_weights": dict(zip(up_names, up_w.tolist())),
        "full_blend_weights": dict(zip(full_names, full_w.tolist())),
        "upload_ridge_final": upload_ridge_ok,
        "flag_means_when_present": flag_means,
        "flag_correlations": flag_corr,
        "error_by_prediction_quintile": err.reset_index().to_dict(orient="records"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (REPORTS / "appeal_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame({"y": y, **{k: v for k, v in all_preds.items()}}).to_csv(REPORTS / "appeal_oof.csv.gz", index=False)
    print("saved", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
