"""Re-run the reproducible PawFund pipeline from the extracted starter archive.

Usage (from project root):
    python scripts/run_all.py                 # full pipeline (~25-35 min on CPU)
    python scripts/run_all.py --resume        # keep existing embeddings/stat cache
    python scripts/run_all.py --skip-embeddings

Prerequisites:
    data/raw/competition/extracted/petfinder-adoption-prediction/...
    data/raw/competition/extracted/petfinder-pawpularity-score/...

The extracted archive is obtained from the public Kaggle starter zip; raw data
is intentionally not redistributed in the source package.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def run(label, cmd, env):
    t = time.time()
    print(f"\n=== {label} ===", flush=True)
    r = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if r.returncode != 0:
        raise SystemExit(f"step failed ({r.returncode}): {label}")
    print(f"=== {label} done in {time.time() - t:.1f}s ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-embeddings", action="store_true")
    args = ap.parse_args()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    py = sys.executable
    data_ok = (ROOT / "data/raw/competition/extracted/petfinder-adoption-prediction/train/train.csv").exists()
    if not data_ok:
        raise SystemExit("Starter archive not extracted. See README → Data setup.")
    run("tabular + sentiment features", [py, "scripts/build_tabular_features.py"], env)
    if not args.skip_embeddings and not (args.resume and (ROOT / "data/processed/embeddings_adoption.npy").exists()):
        run("frozen MobileNet embeddings", [py, "scripts/extract_embeddings.py", "--dataset", "both", "--threads", "16"], env)
    if not (args.resume and (ROOT / "data/processed/stats_adoption.csv.gz").exists() and (ROOT / "data/processed/stats_pawpularity.csv.gz").exists()):
        run("photo statistics", [py, "scripts/build_image_stats.py"], env)
    run("offline encoder state", [py, "scripts/export_embedder.py"], env)
    run("GiveWise synthetic pilot + policy", [py, "scripts/train_giving.py"], env)
    run("PawAppeal", [py, "scripts/train_appeal.py"], env)
    run("RescueTriage", [py, "scripts/train_adoption.py"], env)
    run("unit economics", [py, "scripts/cost_model.py"], env)
    run("demo data", [py, "scripts/build_demo_data.py"], env)
    run("figures", [py, "scripts/make_figures.py"], env)
    run("reports", [py, "scripts/make_reports.py"], env)
    print("\nPipeline complete. Now run: python -m pytest -q; python app/app.py", flush=True)


if __name__ == "__main__":
    main()
