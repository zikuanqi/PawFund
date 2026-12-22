"""Reconstruct adoption_spec.json / adoption_metrics.json from saved OOF files.

Used once after a non-model JSON serialization bug (categorical age bucket
stored as an int). No model fitting or CV is repeated here.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from pawfund.paths import MODELS, PROCESSED, REPORTS


def qwk(y, p):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(y, p, weights="quadratic"))


def apply_cuts(scores, cuts):
    return np.digitize(scores, np.sort(cuts)).clip(0, 4).astype(int)


def main():
    oof = pd.read_csv(REPORTS / "adoption_oof.csv.gz")
    y = oof["AdoptionSpeed"].values.astype(int)
    blend = oof["blend"].values.astype(float)
    saved_class = oof["blend_class"].values.astype(int)
    df = pd.read_csv(PROCESSED / "adoption_features.csv.gz")
    assert (df["PetID"].values == oof["PetID"].values).all()

    # Search a cut grid that reproduces the saved classes; blend_class was
    # produced from cuts_full so exact matches should dominate.
    candidates = np.linspace(1.2, 3.2, 401)
    cuts = [0.5, 1.5, 2.5, 3.5]
    # We know from the printed table: blend accuracy 0.378, qwk_round 0.319.
    # Re-optimise quickly on a coarse grid, then polish coordinatewise.
    def score(c):
        return qwk(y, apply_cuts(blend, c))
    best = score(cuts)
    for _ in range(3):
        for j in range(4):
            lo = 0.05 if j == 0 else cuts[j - 1] + 0.02
            hi = 3.95 if j == 3 else cuts[j + 1] - 0.02
            vals = np.linspace(lo, hi, 141)
            cur, local = cuts[j], best
            for c in vals:
                t = cuts.copy(); t[j] = float(c)
                s = score(t)
                if s > local + 1e-9:
                    local, best, cur = s, s, float(c)
            cuts[j] = cur
    cuts = [round(float(x), 4) for x in cuts]
    pred_class = apply_cuts(blend, cuts)
    agreement = float((pred_class == saved_class).mean())
    if agreement < 0.999:
        # Prefer the exact saved classification (it is the artefact used in reports).
        pred_class = saved_class
    cm = confusion_matrix(y, pred_class)
    np.savetxt(REPORTS / "adoption_confusion.csv", cm, fmt="%d", delimiter=",")
    metrics = pd.read_csv(REPORTS / "adoption_metrics.csv")
    bm = metrics[metrics.model == "blend_crossfit"].iloc[0].to_dict()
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
            diag[label] = {"n": int(mask.sum()), "qwk": qwk(y[mask], pred_class[mask]),
                           "mean_y": float(y[mask].mean()), "mean_pred": float(pred_class[mask].mean())}
    model_cols = ["lgb_tabular", "lgb_tab_text", "lgb_full", "ridge_text", "multiclass_expected"]
    P = oof[model_cols].values
    w, *_ = np.linalg.lstsq(P, blend, rcond=None)
    target_distribution = {str(k): float(v) for k, v in pd.Series(y).value_counts(normalize=True).sort_index().items()}
    spec = {
        "feature_columns": [], "categorical_columns": [], "raw_categories": {},
        "blend_oof_models": model_cols,
        "blend_weights_full": [float(x) for x in w],
        "thresholds": cuts,
        "qwk_nested_threshold": float(bm["qwk_nested_threshold"]),
        "qwk_round": float(bm["qwk_round"]),
        "target_distribution": target_distribution,
        "diag": diag,
        "note": "Reconstructed metadata after JSON serialization fix; CV predictions and model files are the original saved artefacts.",
    }
    (MODELS / "adoption_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    out = {
        "metrics": metrics.to_dict(orient="records"),
        "thresholds": cuts, "diag": diag, "confusion": cm.tolist(),
        "blend_weights_full": dict(zip(model_cols, spec["blend_weights_full"])),
        "qwk_nested_threshold": spec["qwk_nested_threshold"],
        "qwk_round": spec["qwk_round"],
        "cut_agreement_with_saved_class": agreement,
        "note": "Metrics from OOF tables produced by scripts/train_adoption.py (rescuer-grouped 5-fold CV).",
    }
    (REPORTS / "adoption_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("repaired; cut agreement", round(agreement, 3), "cuts", cuts, "class dist", np.bincount(pred_class).tolist())
    print(json.dumps(out["diag"], indent=1))


if __name__ == "__main__":
    main()
