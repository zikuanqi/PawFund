"""Feature map for the interpretable GiveWise logistic/Ridge policy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .synthetic import CHAN_MAP, SEG_MAP


def _codes(df: pd.DataFrame, col: str, mapping: dict[str, int]) -> np.ndarray:
    values = df[col].to_numpy()
    if values.dtype.kind in "OUS":
        return np.array([mapping.get(str(x), 0) for x in values], dtype=int)
    return values.astype(int)


GIVING_LOGIT_FEATURES = [
    "appeal", "stay_risk", "affinity", "match_active", "streak_log", "prior_gifts",
    "prior_amount", "is_mobile", "is_weekend", "seg_1", "seg_2", "seg_3",
    "chan_1", "chan_2", "chan_3", "log_ask_ratio", "log_ask_sq",
    "lr_x_seg_1", "lr_x_seg_2", "lr_x_seg_3", "lr_x_aff", "lr_x_appeal",
    "lr_x_match", "lr_x_streak",
]


def add_policy_features(df: pd.DataFrame, ask) -> pd.DataFrame:
    n = len(df)
    seg = _codes(df, "segment", SEG_MAP)
    chan = _codes(df, "channel", CHAN_MAP)
    ask = np.broadcast_to(np.asarray(ask, dtype=float), (n,))
    log_ratio = np.log(ask / 25.0)
    streak_log = np.log1p(df["streak"].to_numpy(float))
    affinity = df["affinity"].to_numpy(float)
    appeal = df["appeal"].to_numpy(float)
    match = df["match_active"].to_numpy(float)
    d = {
        "appeal": appeal, "stay_risk": df["stay_risk"].to_numpy(float), "affinity": affinity,
        "match_active": match, "streak_log": streak_log,
        "prior_gifts": np.minimum(df["prior_gifts"].to_numpy(float), 5),
        "prior_amount": df["prior_amount"].to_numpy(float),
        "is_mobile": df["is_mobile"].to_numpy(float), "is_weekend": df["is_weekend"].to_numpy(float),
        "seg_1": (seg == 1).astype(float), "seg_2": (seg == 2).astype(float),
        "seg_3": (seg == 3).astype(float),
        "chan_1": (chan == 1).astype(float), "chan_2": (chan == 2).astype(float),
        "chan_3": (chan == 3).astype(float),
        "log_ask_ratio": log_ratio, "log_ask_sq": log_ratio ** 2,
        "lr_x_seg_1": log_ratio * (seg == 1), "lr_x_seg_2": log_ratio * (seg == 2),
        "lr_x_seg_3": log_ratio * (seg == 3), "lr_x_aff": log_ratio * affinity,
        "lr_x_appeal": log_ratio * appeal, "lr_x_match": log_ratio * match,
        "lr_x_streak": log_ratio * streak_log,
    }
    return pd.DataFrame(d, columns=GIVING_LOGIT_FEATURES)
