"""GiveWise contextual ask policy loaded from the synthetic-pilot experiment."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from .giving_features import add_policy_features
from .paths import MODELS


class AskPolicy:
    def __init__(self):
        bundle = joblib.load(MODELS / "giving_models.joblib")
        self.clf = bundle.get("classifier") or bundle.get("calibrated_classifier")
        self.gift = bundle["gift_model"]
        self.smear = float(bundle["smear"])
        self.spec = json.loads((MODELS / "giving_spec.json").read_text(encoding="utf-8"))
        self.features = self.spec["features"]
        self.grid = [float(x) for x in self.spec["ask_grid"]]

    def _frame(self, ctx: dict, asks) -> pd.DataFrame:
        # Build a context row first, then expand over ask candidates.  Segment
        # and channel names are accepted and encoded inside add_policy_features.
        base = {
            "segment": str(ctx.get("segment", "new")),
            "channel": str(ctx.get("channel", "direct")),
            "appeal": float(np.clip(ctx.get("appeal", 0.55), 0, 1)),
            "stay_risk": float(np.clip(ctx.get("stay_risk", 0.5), 0, 1)),
            "affinity": float(np.clip(ctx.get("affinity", 0.5), 0, 1)),
            "match_active": int(bool(ctx.get("match_active", False))),
            "streak": float(max(0, ctx.get("streak", 0))),
            "prior_gifts": float(max(0, ctx.get("prior_gifts", 0))),
            "prior_amount": float(max(0, ctx.get("prior_amount", 0))),
            "is_mobile": int(bool(ctx.get("is_mobile", 0))),
            "is_weekend": int(bool(ctx.get("is_weekend", 0))),
        }
        seq = list(asks) if hasattr(asks, "__len__") else [asks]
        df = pd.DataFrame([base] * len(seq))
        return add_policy_features(df, np.asarray(seq, dtype=float))[self.features]

    def evaluate(self, ctx: dict, asks=None) -> list[dict]:
        if asks is None:
            asks = self.grid
        X = self._frame(ctx, asks)
        probs = self.clf.predict_proba(X)[:, 1]
        gift = np.exp(self.gift.predict(X)) * self.smear
        revenue = probs * gift
        return [
            {"ask": int(a), "conversion_probability": float(p), "expected_gift_if_convert": float(g),
             "expected_revenue": float(r)}
            for a, p, g, r in zip(asks, probs, gift, revenue)
        ]

    def recommend(self, ctx: dict) -> dict:
        evals = self.evaluate(ctx)
        best = max(evals, key=lambda x: x["expected_revenue"])
        return {
            "recommended_ask": int(best["ask"]),
            "expected_revenue": round(best["expected_revenue"], 4),
            "expected_gift_if_convert": round(best["expected_gift_if_convert"], 2),
            "conversion_probability": round(best["conversion_probability"], 4),
            "alternatives": [
                {"ask": e["ask"], "expected_revenue": round(e["expected_revenue"], 4)}
                for e in evals
            ],
            "model": "GiveWise v1 (synthetic pilot; offline evaluation)",
        }


def load_giving_metrics() -> dict:
    from .paths import REPORTS

    p = REPORTS / "giving_metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
