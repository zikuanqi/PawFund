"""Image pre-processing, low-level photo statistics and frozen CNN embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


STAT_NAMES = [
    "aspect_ratio",
    "brightness",
    "contrast",
    "saturation",
    "colorfulness",
    "sharpness",
    "entropy",
    "center_brightness_delta",
    "warm_balance",
    "dark_fraction",
    "bright_fraction",
]


def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return im.copy()


def compute_image_stats(im: Image.Image) -> dict[str, float]:
    """Cheap photo statistics computed from a 256px square resize."""
    w, h = im.size
    rgb = np.asarray(im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    sat = np.divide(mx - mn, mx, out=np.zeros_like(mx), where=mx > 0)
    rg = r - g
    yb = 0.5 * (r + g) - b
    colorfulness = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    # A simple, deterministic Laplacian energy measure of edge crispness.
    lap = (
        -4 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    hist = np.histogram(gray, bins=32, range=(0, 1))[0].astype(np.float64)
    p = hist / max(hist.sum(), 1)
    entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    center = gray[64:192, 64:192].mean()
    border = np.concatenate([gray[:48].ravel(), gray[-48:].ravel(), gray[:, :48].ravel(), gray[:, -48:].ravel()]).mean()
    return {
        "aspect_ratio": float(w / max(h, 1)),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "saturation": float(sat.mean()),
        "colorfulness": float(colorfulness),
        "sharpness": float(lap.var()),
        "entropy": entropy,
        "center_brightness_delta": float(center - border),
        "warm_balance": float(((r - b).mean() + 1) / 2),
        "dark_fraction": float((gray < 0.2).mean()),
        "bright_fraction": float((gray > 0.8).mean()),
    }


def __getattr__(name):
    # Keep torch optional for pure data-prep code that only imports image stats.
    if name in {"EmbeddingExtractor", "TORCH_MEAN", "TORCH_STD"}:
        from . import cnn

        return getattr(cnn, name)
    raise AttributeError(name)
