"""Documented synthetic donation-session simulator for the GiveWise policy lab.

There are no real donor logs in the starter data.  These transactions are
therefore *synthetic* and are used only to (a) develop a contextual ask policy
and (b) test that the policy recovers known structure.  They are not evidence
of live donation uplift.  All parameters are explicit and can be replaced by
real pilot logs without changing the model interface.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ASK_GRID = np.array([10, 20, 30, 50], dtype=float)
SEGMENTS = ["new", "returning", "pet_parent", "gift_buyer"]
CHANNELS = ["direct", "shared", "pack", "email"]
SEG_MAP = {s: i for i, s in enumerate(SEGMENTS)}
CHAN_MAP = {c: i for i, c in enumerate(CHANNELS)}
SEG_EFFECT = np.array([0.0, 0.70, 0.25, 0.15])
CHANNEL_EFFECT = np.array([0.0, 0.35, 0.50, 0.20])
ELASTICITY = np.array([1.00, 0.65, 0.90, 0.45])
GIFT_SIGMA = 0.18
TARGET_BASE_CONVERSION = 0.060


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def sample_contexts(n: int, rng: np.random.Generator) -> pd.DataFrame:
    seg = rng.choice(4, n, p=[0.40, 0.22, 0.23, 0.15])
    channel = rng.choice(4, n, p=[0.36, 0.30, 0.20, 0.14])
    appeal = 0.10 + 0.80 * rng.beta(3.0, 2.0, n)
    stay_risk = rng.beta(2.2, 2.2, n)
    affinity = rng.beta(2.2, 2.2, n)
    # Returning supporters and existing pet parents have slightly stronger ties.
    affinity = np.clip(affinity + 0.08 * (seg == 1) + 0.05 * (seg == 2), 0, 1)
    match_active = rng.binomial(1, 0.30, n)
    streak = np.clip(rng.poisson(np.where(seg == 0, 0.4, 1.7)), 0, 30)
    prior_gifts = np.where(seg == 0, 0, np.clip(rng.poisson(1.6, n), 0, 12))
    prior_amount = np.where(prior_gifts > 0, np.clip(rng.normal(31, 10, n), 10, 80), 0.0)
    mobile = rng.binomial(1, 0.66, n)
    weekend = rng.binomial(1, 0.30, n)
    return pd.DataFrame({
        "segment": seg, "channel": channel, "appeal": appeal, "stay_risk": stay_risk,
        "affinity": affinity, "match_active": match_active, "streak": streak,
        "prior_gifts": prior_gifts, "prior_amount": prior_amount,
        "is_mobile": mobile, "is_weekend": weekend,
    })


def _logit_without_intercept(ctx: pd.DataFrame, ask: np.ndarray | float) -> np.ndarray:
    seg = np.asarray(ctx["segment"]).astype(int)
    channel = np.asarray(ctx["channel"]).astype(int)
    ask = np.broadcast_to(np.asarray(ask, dtype=float), (len(ctx),))
    e = (
        ELASTICITY[seg]
        - 0.25 * (ctx["affinity"].to_numpy(float) - 0.50)
        - 0.15 * (ctx["appeal"].to_numpy(float) - 0.55)
        - 0.12 * ctx["match_active"].to_numpy(float)
    )
    log_ratio = np.log(ask / 25.0)
    z = (
        1.30 * (ctx["appeal"].to_numpy(float) - 0.55)
        + 0.90 * (ctx["affinity"].to_numpy(float) - 0.50)
        + 0.25 * (ctx["stay_risk"].to_numpy(float) - 0.50)
        + 0.35 * ctx["match_active"].to_numpy(float)
        + 0.10 * np.log1p(ctx["streak"].to_numpy(float))
        + SEG_EFFECT[seg]
        + CHANNEL_EFFECT[channel]
        + 0.05 * np.minimum(ctx["prior_gifts"].to_numpy(float), 5)
        + 0.10 * ctx["is_weekend"].to_numpy(float)
        + 0.05 * ctx["is_mobile"].to_numpy(float)
        - e * log_ratio
        - 0.22 * log_ratio ** 2
    )
    return z


def calibrate_intercept(ctx: pd.DataFrame) -> float:
    """Find intercept so the mean RM25 conversion probability is 6%."""
    z25 = _logit_without_intercept(ctx, 25.0)
    lo, hi = -10.0, 2.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if sigmoid(mid + z25).mean() > TARGET_BASE_CONVERSION:
            hi = mid
        else:
            lo = mid
    return float((lo + hi) / 2)


def true_conversion(ctx: pd.DataFrame, ask, intercept: float) -> np.ndarray:
    return sigmoid(intercept + _logit_without_intercept(ctx, ask))


def true_expected_gift(ctx: pd.DataFrame, ask) -> np.ndarray:
    ask = np.broadcast_to(np.asarray(ask, dtype=float), (len(ctx),))
    seg = np.asarray(ctx["segment"]).astype(int)
    mu_extra = (
        -0.02
        + 0.08 * np.isin(seg, [1, 2, 3])
        + 0.05 * (ctx["affinity"].to_numpy(float) - 0.5)
        + 0.03 * ctx["match_active"].to_numpy(float)
    )
    return ask * np.exp(mu_extra + 0.5 * GIFT_SIGMA ** 2)


def true_expected_revenue(ctx: pd.DataFrame, ask, intercept: float) -> np.ndarray:
    return true_conversion(ctx, ask, intercept) * true_expected_gift(ctx, ask)


def simulate_sessions(n: int, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Randomised 'pilot' logs: every session sees a uniformly random ask."""
    rng = np.random.default_rng(seed)
    ctx = sample_contexts(n, rng)
    base_ctx = sample_contexts(25000, np.random.default_rng(seed + 99))
    intercept = calibrate_intercept(base_ctx)
    assigned_idx = rng.integers(0, len(ASK_GRID), n)
    ask = ASK_GRID[assigned_idx]
    p_conv = true_conversion(ctx, ask, intercept)
    converted = rng.random(n) < p_conv
    seg = ctx["segment"].to_numpy(int)
    mu_extra = (
        -0.02 + 0.08 * np.isin(seg, [1, 2, 3])
        + 0.05 * (ctx["affinity"].to_numpy(float) - 0.5)
        + 0.03 * ctx["match_active"].to_numpy(float)
    )
    gift_uncensored = ask * np.exp(mu_extra + rng.normal(0, GIFT_SIGMA, n))
    gift = np.where(converted, np.maximum(5.0, np.round(gift_uncensored)), 0.0)
    out = ctx.copy()
    out["session_id"] = np.arange(n)
    out["ask"] = ask
    out["converted"] = converted.astype(int)
    out["gift"] = gift
    out["revenue"] = gift
    out["propensity"] = 1.0 / len(ASK_GRID)
    meta = {
        "intercept": intercept,
        "target_base_conversion_rm25": TARGET_BASE_CONVERSION,
        "observed_conversion": float(converted.mean()),
        "observed_mean_gift_when_converting": float(gift[converted].mean()),
        "observed_revenue_per_session": float(gift.mean()),
        "n": n,
        "seed": seed,
        "ask_grid": ASK_GRID.tolist(),
        "segments": SEGMENTS,
        "channels": CHANNELS,
        "note": "Synthetic randomised pilot logs; not real donor behaviour.",
    }
    return out, meta


def add_encoded_features(df: pd.DataFrame, ask) -> pd.DataFrame:
    """Model input columns; ask is a scalar or array-like (broadcast)."""
    n = len(df)
    ask = np.broadcast_to(np.asarray(ask, dtype=float), (n,))
    return pd.DataFrame({
        "segment_code": df["segment"].to_numpy(int),
        "channel_code": df["channel"].to_numpy(int),
        "appeal": df["appeal"].to_numpy(float),
        "stay_risk": df["stay_risk"].to_numpy(float),
        "affinity": df["affinity"].to_numpy(float),
        "match_active": df["match_active"].to_numpy(float),
        "streak": df["streak"].to_numpy(float),
        "prior_gifts": df["prior_gifts"].to_numpy(float),
        "prior_amount": df["prior_amount"].to_numpy(float),
        "is_mobile": df["is_mobile"].to_numpy(float),
        "is_weekend": df["is_weekend"].to_numpy(float),
        "ask": ask,
        "log_ask_ratio": np.log(ask / 25.0),
    })


GIVING_FEATURES = [
    "segment_code", "channel_code", "appeal", "stay_risk", "affinity", "match_active",
    "streak", "prior_gifts", "prior_amount", "is_mobile", "is_weekend", "ask", "log_ask_ratio",
]
GIVING_CATS = ["segment_code", "channel_code"]
