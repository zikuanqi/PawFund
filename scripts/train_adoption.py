"""Train and validate the RescueTriage adoption-wait model (QWK).

Validation design
-----------------
* Rescuer-grouped, target-stratified 5-fold CV on AdoptionSpeed (0 = same week
  ... 4 = over 6 months/no adoption).  No rescuer appears in both train and
  validation, which is stricter than the common shuffled split and mirrors the
  original competition's new-rescuer test setting more closely.
* TF-IDF, SVD, PCA, category maps and models are fitted on training folds only
  for the Ridge text model; unsupervised text/image reductions use inputs only.
* Thresholds and blend weights are evaluated cross-fitted, not tuned on the
  same rows used to report their score.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import hstack
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from pawfund.image_features import STAT_NAMES
from pawfund.paths import MODELS, PROCESSED, REPORTS

warnings.filterwarnings("ignore")

SEED = 42
N_FOLDS = 5
RAW_CATS = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize",
            "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "State", "age_bucket"]
RAW_NUMS = ["Age", "Fee", "Quantity", "VideoAmt", "PhotoAmt", "log_fee", "log_age",
            "is_free", "breed2_present", "color_count", "has_med_issue", "fully_vaccinated",
            "is_sterilized", "photo_per_pet", "video_per_photo", "rescuer_count", "breed1_count",
            "state_count", "has_photo"]
TEXT_NUMS = ["desc_len", "desc_words", "desc_unique_words", "desc_unique_ratio", "desc_sentences",
             "desc_avg_word_len", "desc_exclam", "desc_question", "desc_digits", "has_name",
             "name_len", "kw_vaccinated", "kw_healthy", "kw_playful", "kw_friendly", "kw_litter",
             "kw_rescue", "kw_adopt", "sent_score", "sent_magnitude", "sent_n_sentences",
             "sent_pos_frac", "sent_neg_frac", "sent_n_entities", "sent_mean_sentence_mag",
             "sent_max_entity_salience"]

LGB_PARAMS = dict(
    objective="regression",
    n_estimators=1300,
    learning_rate=0.025,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.65,
    reg_alpha=0.4,
    reg_lambda=2.0,
    random_state=SEED,
    n_jobs=16,
    verbose=-1,
)
CLF_PARAMS = dict(LGB_PARAMS, objective="multiclass", num_class=5, n_estimators=800,
                  learning_rate=0.03, colsample_bytree=0.6)


def qwk(y, p):
    return float(cohen_kappa_score(y, p, weights="quadratic"))


def apply_cuts(scores, cuts):
    return np.digitize(scores, np.sort(cuts)).clip(0, 4).astype(int)


def fit_cuts(y, scores, steps=121):
    """Coordinate search for four ordered ordinal cut points."""
    cuts = [0.5, 1.5, 2.5, 3.5]
    best = qwk(y, apply_cuts(scores, cuts))
    for _ in range(3):
        for j in range(4):
            lo = 0.05 if j == 0 else cuts[j - 1] + 0.02
            hi = 3.95 if j == 3 else cuts[j + 1] - 0.02
            if hi <= lo:
                continue
            candidate_vals = np.linspace(lo, hi, steps)
            cur = cuts[j]
            local = best
            for c in candidate_vals:
                trial = cuts.copy()
                trial[j] = float(c)
                s = qwk(y, apply_cuts(scores, trial))
                if s > local + 1e-9:
                    local, best, cur = s, s, float(c)
            cuts[j] = cur
    return [round(float(x), 4) for x in cuts], best


def crossfit_thresholds(y, scores, cuts=None, folds=None):
    """Report QWK with thresholds fitted on other rows only."""
    if folds is None:
        folds = make_folds(y, np.arange(len(y)), SEED + 7)
    pred = np.zeros(len(y), dtype=int)
    used = []
    for tr, va in folds:
        if cuts is None:
            c, _ = fit_cuts(y[tr], scores[tr])
        else:
            c = cuts
        pred[va] = apply_cuts(scores[va], c)
        used.append(c)
    return qwk(y, pred), int((pred == y).mean() * 10000) / 10000, used


def make_folds(y, groups, seed=SEED, n_folds=N_FOLDS):
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y, groups))


def lgb_cv(X, y, cats, params, folds, seed=SEED):
    oof = np.zeros(len(y), dtype=float)
    for fold, (tr, va) in enumerate(folds):
        model = lgb.LGBMRegressor(**dict(params, random_state=seed + fold))
        model.fit(X.iloc[tr], y[tr], categorical_feature=cats)
        oof[va] = model.predict(X.iloc[va])
        print(f"  fold {fold + 1}/{len(folds)} done, running QWK {qwk(y[va], apply_cuts(oof[va], [0.5,1.5,2.5,3.5])):.4f}", flush=True)
    return oof


def lgb_clf_cv(X, y, cats, params, folds, seed=SEED):
    oof = np.zeros((len(y), 5), dtype=float)
    for fold, (tr, va) in enumerate(folds):
        model = lgb.LGBMClassifier(**dict(params, random_state=seed + fold))
        model.fit(X.iloc[tr], y[tr], categorical_feature=cats)
        oof[va] = model.predict_proba(X.iloc[va])
        print(f"  clf fold {fold + 1}/{len(folds)} done, logloss {log_loss(y[va], oof[va]):.4f}", flush=True)
    return oof


def ridge_text_cv(texts, y, folds):
    oof = np.zeros(len(y), dtype=float)
    for fold, (tr, va) in enumerate(folds):
        vec = TfidfVectorizer(
            ngram_range=(1, 2), max_features=35000, min_df=3, sublinear_tf=True,
            strip_accents="unicode", stop_words="english", token_pattern=r"(?u)\b\w+\b",
        )
        Xtr = vec.fit_transform(texts.iloc[tr])
        Xva = vec.transform(texts.iloc[va])
        model = Ridge(alpha=4.0)
        model.fit(Xtr, y[tr])
        oof[va] = model.predict(Xva)
        print(f"  text fold {fold + 1}/{len(folds)} done", flush=True)
    return oof


def blend_weights(oof_list, y):
    """Constrained simplex weights fitted on a set of OOF predictions."""
    P = np.column_stack(oof_list)
    n = P.shape[1]

    def obj(w):
        return 1.0 - qwk(y, apply_cuts(P @ w, [0.5, 1.5, 2.5, 3.5]))

    best = None
    for start in range(4):
        rng = np.random.default_rng(SEED + start)
        w0 = rng.dirichlet(np.ones(n))
        res = minimize(
            obj, w0, method="SLSQP", bounds=[(0, 1)] * n,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
            options={"maxiter": 120, "ftol": 1e-9},
        )
        if best is None or res.fun < best.fun:
            best = res
    # Light polishing around the best point using coordinate random search.
    w = np.clip(best.x, 0, None)
    w /= w.sum()
    cur = 1 - obj(w)
    for _ in range(2500):
        i, j = rng.choice(n, size=2, replace=False)
        step = rng.uniform(0.002, 0.03)
        trial = w.copy()
        trial[i] += step
        trial[j] -= step
        trial = np.clip(trial, 0, 1)
        if trial.sum() > 0:
            trial /= trial.sum()
            s = qwk(y, apply_cuts(P @ trial, [0.5, 1.5, 2.5, 3.5]))
            if s > cur + 1e-9:
                w, cur = trial, s
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller ensemble for debugging")
    args = ap.parse_args()
    t0 = time.time()
    MODELS.mkdir(exist_ok=True, parents=True)
    REPORTS.mkdir(exist_ok=True, parents=True)
    df = pd.read_csv(PROCESSED / "adoption_features.csv.gz")
    y = df["AdoptionSpeed"].values.astype(int)
    df["has_photo"] = (df["PhotoAmt"] > 0).astype(int)

    stats_path = PROCESSED / "stats_adoption.csv.gz"
    has_stats = stats_path.exists()
    if has_stats:
        stats = pd.read_csv(stats_path)
        if len(stats) == len(df):
            df[STAT_NAMES] = stats
        else:
            has_stats = False
    emb_path = PROCESSED / "embeddings_adoption.npy"
    has_emb = emb_path.exists()
    print(f"rows={len(df)} | stats={has_stats} | embeddings={has_emb}", flush=True)

    # ---------- unsupervised text representation ----------
    vec_all = TfidfVectorizer(
        ngram_range=(1, 2), max_features=32000, min_df=3, sublinear_tf=True,
        strip_accents="unicode", stop_words="english", token_pattern=r"(?u)\b\w+\b",
    )
    Xtext_all = vec_all.fit_transform(df["Description"].fillna(""))
    svd = TruncatedSVD(n_components=48, random_state=SEED)
    text_svd = svd.fit_transform(Xtext_all).astype(np.float32)
    text_cols = [f"txt_svd_{i:02d}" for i in range(text_svd.shape[1])]
    for i, c in enumerate(text_cols):
        df[c] = text_svd[:, i]
    print("text tfidf", Xtext_all.shape, "svd variance", float(svd.explained_variance_ratio_.sum()), flush=True)

    img_cols = []
    if has_emb:
        Z = np.load(emb_path).astype(np.float32)
        if Z.shape[0] != len(df):
            raise ValueError(f"embedding rows {Z.shape[0]} != {len(df)}")
        pca = PCA(n_components=48, random_state=SEED)
        Zp = pca.fit_transform(Z).astype(np.float32)
        img_cols = [f"img_pc_{i:02d}" for i in range(Zp.shape[1])]
        for i, c in enumerate(img_cols):
            df[c] = Zp[:, i]
        print("image PCA variance", float(pca.explained_variance_ratio_.sum()), flush=True)

    stat_cols = STAT_NAMES if has_stats else []
    base_num = RAW_NUMS + TEXT_NUMS + stat_cols
    for c in RAW_CATS:
        df[c] = df[c].astype("category")

    # Change has_photo already inserted; make sure order/list exists.
    X_tab = df[RAW_NUMS + TEXT_NUMS + RAW_CATS].copy()
    X_tab_text = df[RAW_NUMS + TEXT_NUMS + text_cols + RAW_CATS].copy()
    full_cols = RAW_NUMS + TEXT_NUMS + stat_cols + text_cols + img_cols + RAW_CATS
    X_full = df[full_cols].copy()

    jobs = {
        "lgb_tabular": (X_tab, dict(LGB_PARAMS, n_estimators=900)),
        "lgb_tab_text": (X_tab_text, dict(LGB_PARAMS, n_estimators=1100)),
        "lgb_full": (X_full, LGB_PARAMS),
    }
    if args.quick:
        jobs = {"lgb_tab_text": jobs["lgb_tab_text"]}

    groups = df["RescuerID"].astype(str).values
    folds = make_folds(y, groups, SEED)
    cross_folds = make_folds(y, groups, SEED + 17)
    oof = {}
    for name, (X, p) in jobs.items():
        print("training", name, X.shape, flush=True)
        oof[name] = lgb_cv(X, y, RAW_CATS, p, folds)
        print("  ", name, "OOF QWK", round(qwk(y, apply_cuts(oof[name], [0.5,1.5,2.5,3.5])), 4), flush=True)

    print("training text ridge", flush=True)
    oof["ridge_text"] = ridge_text_cv(df["Description"].fillna(""), y, folds)
    print("  ridge OOF QWK", round(qwk(y, apply_cuts(oof["ridge_text"], [0.5,1.5,2.5,3.5])), 4), flush=True)

    clf_prob = None
    if not args.quick:
        print("training multiclass full", flush=True)
        clf_prob = lgb_clf_cv(X_full, y, RAW_CATS, CLF_PARAMS, folds)
        exp_clf = clf_prob @ np.arange(5)
        print("  multiclass expected QWK", round(qwk(y, apply_cuts(exp_clf, [0.5,1.5,2.5,3.5])), 4),
              "argmax QWK", round(qwk(y, clf_prob.argmax(1)), 4),
              "logloss", round(log_loss(y, clf_prob), 4), flush=True)
        oof["multiclass_expected"] = exp_clf

    names = list(oof.keys())
    P = np.column_stack([oof[n] for n in names])
    # Cross-fitted blend: weights (and thresholds) learned without each scored fold.
    blend_pred = np.zeros(len(y), dtype=float)
    blend_weights_folds = []
    for tr, va in cross_folds:
        wf = blend_weights([P[tr, i] for i in range(P.shape[1])], y[tr])
        blend_pred[va] = P[va] @ wf
        blend_weights_folds.append(wf.tolist())
    w_full = blend_weights([P[:, i] for i in range(P.shape[1])], y)
    blend_qwk_cf, acc_cf, cf_cuts = crossfit_thresholds(y, blend_pred, folds=cross_folds)
    cuts_full, qwk_cut_full = fit_cuts(y, blend_pred)

    # Metrics table for each base and the blend.
    rows = []
    for i, n in enumerate(names):
        s = P[:, i]
        c, _ = fit_cuts(y, s)
        # honest cross-fitted thresholds
        q_cf, acc_cf_i, _ = crossfit_thresholds(y, s, folds=cross_folds)
        rows.append({
            "model": n,
            "qwk_round": qwk(y, apply_cuts(s, [0.5, 1.5, 2.5, 3.5])),
            "qwk_nested_threshold": q_cf,
            "qwk_oof_tuned_threshold": fit_cuts(y, s)[1],
            "accuracy": float((apply_cuts(s, c) == y).mean()),
            "macro_f1": float(f1_score(y, apply_cuts(s, c), average="macro")),
        })
    rows.append({
        "model": "blend_crossfit",
        "qwk_round": qwk(y, apply_cuts(blend_pred, [0.5, 1.5, 2.5, 3.5])),
        "qwk_nested_threshold": blend_qwk_cf,
        "qwk_oof_tuned_threshold": qwk_cut_full,
        "accuracy": acc_cf,
        "macro_f1": float(f1_score(y, apply_cuts(blend_pred, cuts_full), average="macro")),
    })
    metrics = pd.DataFrame(rows)
    metrics.to_csv(REPORTS / "adoption_metrics.csv", index=False)
    print(metrics.round(4).to_string(index=False), flush=True)

    # Confusion matrix and per-species/age diagnostics using the single blend cuts.
    blend_class = apply_cuts(blend_pred, cuts_full)
    cm = confusion_matrix(y, blend_class)
    np.savetxt(REPORTS / "adoption_confusion.csv", cm, fmt="%d", delimiter=",")
    diag = {}
    for label, mask in {
        "dog": (df["Type"] == 1).values,
        "cat": (df["Type"] == 2).values,
        "baby": (df["age_bucket"].astype(str) == "baby").values,
        "young": (df["age_bucket"].astype(str) == "young").values,
        "adult": (df["age_bucket"].astype(str) == "adult").values,
        "senior": (df["age_bucket"].astype(str) == "senior").values,
    }.items():
        if mask.sum() > 20:
            diag[label] = {
                "n": int(mask.sum()),
                "qwk": qwk(y[mask], blend_class[mask]),
                "mean_y": float(y[mask].mean()),
                "mean_pred": float(blend_class[mask].mean()),
            }
    pd.DataFrame(oof).assign(AdoptionSpeed=y, blend=blend_pred, blend_class=blend_class,
                             PetID=df["PetID"].values).to_csv(REPORTS / "adoption_oof.csv.gz", index=False)

    # ---------- final artefacts for the app / inspection ----------
    # Retrain the full-feature regressor and classifier on all labelled rows.
    final_reg = lgb.LGBMRegressor(**LGB_PARAMS)
    final_reg.fit(X_full, y, categorical_feature=RAW_CATS)
    joblib.dump(final_reg, MODELS / "adoption_lgbm_full.joblib")
    final_clf = lgb.LGBMClassifier(**CLF_PARAMS)
    final_clf.fit(X_full, y, categorical_feature=RAW_CATS)
    joblib.dump(final_clf, MODELS / "adoption_lgbm_clf.joblib")
    # The text pipeline is also retained for transparency.
    text_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=35000, min_df=3, sublinear_tf=True,
                               strip_accents="unicode", stop_words="english", token_pattern=r"(?u)\b\w+\b")
    Xt = text_vec.fit_transform(df["Description"].fillna(""))
    text_reg = Ridge(alpha=4.0).fit(Xt, y)
    joblib.dump({"vectorizer": text_vec, "model": text_reg}, MODELS / "adoption_ridge_text.joblib")

    spec = {
        "feature_columns": full_cols,
        "categorical_columns": RAW_CATS,
        "raw_categories": {c: [str(v) for v in df[c].cat.categories] for c in RAW_CATS},
        "blend_oof_models": names,
        "blend_weights_full": [float(x) for x in w_full],
        "thresholds": cuts_full,
        "qwk_nested_threshold": blend_qwk_cf,
        "qwk_round": float(qwk(y, apply_cuts(blend_pred, [0.5, 1.5, 2.5, 3.5]))),
        "target_distribution": {str(k): float(v) for k, v in pd.Series(y).value_counts(normalize=True).sort_index().items()},
        "diag": diag,
    }
    (MODELS / "adoption_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    (REPORTS / "adoption_metrics.json").write_text(
        json.dumps({
            "metrics": metrics.to_dict(orient="records"),
            "blend_weights_full": names and dict(zip(names, spec["blend_weights_full"])),
            "blend_weights_folds": blend_weights_folds,
            "thresholds": cuts_full,
            "diag": diag,
            "confusion": cm.tolist(),
            "elapsed_sec": round(time.time() - t0, 1),
            "has_images": bool(has_emb),
            "has_stats": bool(has_stats),
        }, indent=2),
        encoding="utf-8",
    )
    print("saved artefacts in", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
