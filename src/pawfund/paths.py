"""Portable project paths.

The Kaggle notebook sets PAWFUND_ROOT explicitly.  Everything else in the app
resolves relative to this file so the project works from any current directory.
"""

from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(os.environ.get("PAWFUND_ROOT", Path(__file__).resolve().parents[2])).resolve()
RAW = ROOT / "data" / "raw" / "competition" / "extracted"
ADOPTION = RAW / "petfinder-adoption-prediction"
PAWPULARITY = RAW / "petfinder-pawpularity-score"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
APP = ROOT / "app"
SUBMISSION = ROOT / "submission"
