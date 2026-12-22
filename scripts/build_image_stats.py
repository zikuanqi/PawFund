"""Compute cheap photo statistics for both training datasets (parallel, pure CPU)."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from pawfund.image_features import STAT_NAMES, compute_image_stats, load_rgb
from pawfund.paths import ADOPTION, PAWPULARITY, PROCESSED


def _one(args):
    path, fallback = args
    if path and os.path.exists(path):
        try:
            return compute_image_stats(load_rgb(path))
        except Exception:
            pass
    return {k: fallback for k in STAT_NAMES}


def main():
    t0 = time.time()
    workers = max(1, min(8, os.cpu_count() or 1))
    adopt = pd.read_csv(PROCESSED / "adoption_features.csv.gz", usecols=["PetID"])
    paths = [(str(ADOPTION / "train_images" / f"{pid}-1.jpg"), np.nan) for pid in adopt.PetID]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_one, paths, chunksize=128))
    pd.DataFrame(rows, columns=STAT_NAMES).to_csv(PROCESSED / "stats_adoption.csv.gz", index=False)
    print("adoption stats done", len(rows), round(time.time() - t0, 1), "s", flush=True)

    paw = pd.read_csv(PROCESSED / "pawpularity_features.csv.gz", usecols=["Id"])
    paths = [(str(PAWPULARITY / "train" / f"{pid}.jpg"), np.nan) for pid in paw.Id]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_one, paths, chunksize=128))
    pd.DataFrame(rows, columns=STAT_NAMES).to_csv(PROCESSED / "stats_pawpularity.csv.gz", index=False)
    print("all stats done", len(rows), round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
