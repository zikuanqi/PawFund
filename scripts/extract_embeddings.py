"""Extract ResNet-18 image embeddings for the two starter datasets.

We only embed the first adoption photo per pet (matching the profile-level
label) and every Pawpularity training photo.  The pretrained ImageNet model is
used as a frozen feature extractor; no target labels are used here.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from pawfund.paths import ADOPTION, PAWPULARITY, PROCESSED


class ImageList(Dataset):
    def __init__(self, paths: list[Path], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["adoption", "pawpularity", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0, help="debug: only embed N images")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    PROCESSED.mkdir(parents=True, exist_ok=True)
    # On Windows, single-process inference with all available torch threads
    # proved faster and more reliable here than spawning DataLoader workers.
    torch.set_num_threads(args.threads)
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    net = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
    net.classifier[-1] = torch.nn.Identity()
    net.eval()
    dim = 1280

    jobs = {}
    if args.dataset in ("adoption", "both"):
        df = pd.read_csv(ADOPTION / "train" / "train.csv", usecols=["PetID"])
        all_paths = [ADOPTION / "train_images" / f"{pid}-1.jpg" for pid in df.PetID]
        # 341 starter profiles have PhotoAmt == 0 and therefore no -1.jpg.
        existing = [i for i, p in enumerate(all_paths) if p.exists()]
        jobs["adoption"] = (df.PetID.tolist(), [all_paths[i] for i in existing], existing)
    if args.dataset in ("pawpularity", "both"):
        df = pd.read_csv(PAWPULARITY / "train.csv", usecols=["Id"])
        paths = [PAWPULARITY / "train" / f"{pid}.jpg" for pid in df.Id]
        jobs["pawpularity"] = (df.Id.tolist(), paths, list(range(len(paths))))

    for name, (ids, paths, row_indices) in jobs.items():
        out_emb = PROCESSED / f"embeddings_{name}.npy"
        out_ids = PROCESSED / f"embeddings_{name}_ids.csv"
        # Preserve ids for all rows so a future continuation is possible.
        pd.DataFrame({"id": ids}).to_csv(out_ids, index=False)
        out_n = len(ids)
        if args.limit:
            paths = paths[: args.limit]
            row_indices = row_indices[: args.limit]
            out_n = max(row_indices) + 1
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images missing; first: {missing[:3]}")
        emb = np.zeros((out_n, dim), dtype=np.float32)
        loader = DataLoader(
            ImageList(paths, transform),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            prefetch_factor=4 if args.workers else None,
            persistent_workers=bool(args.workers),
        )
        t0 = time.time()
        done = 0
        with torch.inference_mode():
            for xb, idx in loader:
                z = net(xb).numpy().astype(np.float32)
                emb[np.asarray(row_indices)[idx.numpy()]] = z
                done += len(idx)
                if done % (args.batch_size * 10) == 0 or done == len(paths):
                    elapsed = time.time() - t0
                    print(
                        f"[{name}] {done}/{len(paths)} images | "
                        f"{done / max(elapsed, 1e-6):.1f} img/s | {elapsed:.0f}s",
                        flush=True,
                    )
        if args.limit:
            out_emb = PROCESSED / f"embeddings_{name}_debug.npy"
        np.save(out_emb, emb)
        pd.DataFrame({"row": row_indices, "path": [str(p) for p in paths]}).to_csv(
            PROCESSED / f"embeddings_{name}_index.csv", index=False
        )
        print(f"saved {out_emb} shape={emb.shape}", flush=True)


if __name__ == "__main__":
    main()
