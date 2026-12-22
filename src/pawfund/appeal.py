"""Live inference wrapper for the PawAppeal photo-appeal model."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from .image_features import STAT_NAMES
from .paths import MODELS, REPORTS


class AppealPredictor:
    def __init__(self):
        pre = joblib.load(MODELS / "appeal_upload_preprocess.joblib")
        self.pca = pre["pca"]
        self.pc_cols = pre["pc_cols"]
        self.weights = pre["blend_weights"]
        self.lgb = joblib.load(MODELS / "appeal_upload_lgb.joblib")
        self.ridge = None
        rp = MODELS / "appeal_upload_ridge.joblib"
        if rp.exists():
            try:
                self.ridge = joblib.load(rp)
            except Exception:
                self.ridge = None
        self._extractor = None

    @property
    def extractor(self):
        if self._extractor is None:
            from .cnn import EmbeddingExtractor

            self._extractor = EmbeddingExtractor()
        return self._extractor

    def score_from_arrays(self, embedding: np.ndarray, stats: np.ndarray) -> float:
        return float(self.score_batch(
            np.asarray(embedding, dtype=np.float32).reshape(1, -1),
            np.asarray(stats, dtype=np.float32).reshape(1, -1),
        )[0])

    def score_batch(self, embeddings: np.ndarray, stats: np.ndarray) -> np.ndarray:
        z = np.asarray(embeddings, dtype=np.float32)
        s = np.asarray(stats, dtype=np.float32)
        if z.ndim == 1:
            z = z.reshape(1, -1)
        if s.ndim == 1:
            s = s.reshape(1, -1)
        zp = self.pca.transform(z).astype(np.float32)
        X_lgb = pd.DataFrame(np.hstack([s, zp]), columns=STAT_NAMES + self.pc_cols)
        p_lgb = np.asarray(self.lgb.predict(X_lgb), dtype=float)
        w_lgb = float(self.weights.get("upload_lgb", 1.0))
        p = w_lgb * p_lgb
        w_sum = w_lgb
        if self.ridge is not None:
            X_raw = np.hstack([z, s])
            scaler = self.ridge["scaler"]
            names = getattr(scaler, "feature_names_in_", None)
            X_scaled = scaler.transform(pd.DataFrame(X_raw, columns=list(names))) if names is not None else scaler.transform(X_raw)
            p_ridge = np.asarray(self.ridge["model"].predict(X_scaled), dtype=float)
            w_ridge = float(self.weights.get("upload_ridge", 0.0))
            p = p + w_ridge * p_ridge
            w_sum += w_ridge
        return np.clip(p / max(w_sum, 1e-6), 1.0, 100.0)

    def predict_image(self, im) -> dict:
        emb, stats = self.extractor.embed_pil_with_stats(im)
        score = self.score_from_arrays(emb, stats)
        return {"appeal": round(score, 1), **self.describe(score)}

    @staticmethod
    def describe(score: float) -> dict:
        if score >= 80:
            band, note = "Show-stopper", "This photo has real scroll-stopping appeal. Lead with it."
        elif score >= 60:
            band, note = "Eye-catcher", "A strong, clear photo. A close face crop could lift it further."
        elif score >= 40:
            band, note = "Solid snap", "Try a bright, face-on close-up with the eyes in sharp focus."
        else:
            band, note = "Room to glow", "Soft daylight, a closer crop and fewer distractions can help."
        return {
            "appeal_band": band,
            "photo_tip": note,
            "appeal_pct": int(round(score)),
        }


def load_appeal_metrics() -> dict:
    p = REPORTS / "appeal_metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
