"""Build a clean public-repository / submission zip (no raw data, DB or secrets)."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from pawfund.paths import ROOT, SUBMISSION

SKIP_DIRS = {"__pycache__", ".pytest_cache", ".venv", "venv", ".git", "raw", "processed",
             "uploads", "demo_video_work", "kaggle_upload"}
SKIP_NAMES = {"app/.secret_key", ".secret_key", "app/data/pawfund.db", "app/data/pawfund.db-wal",
              "app/data/pawfund.db-shm", "reports/adoption_scored.csv.gz", "reports/demo_candidates_contact.jpg",
              "reports/demo_candidates_all.csv", "reports/demo_candidate_shortlist.txt",
              "submission/PACK_MANIFEST.json", "submission/cover_work.html"}
SKIP_SUFFIXES = {".log", ".pyc", ".pyo"}


def main():
    out = SUBMISSION / "petfinder-ai-fur-good-kaggle-pack.zip"
    manifest = []
    n = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT)
            parts = rel.parts
            if any(part in SKIP_DIRS for part in parts):
                continue
            relstr = "/".join(parts)
            if relstr in SKIP_NAMES or rel.name in SKIP_NAMES or p.suffix.lower() in SKIP_SUFFIXES:
                continue
            if relstr.startswith("app/static/uploads/") and relstr != "app/static/uploads/.gitkeep":
                continue
            # Skip the archive itself if it existed from an earlier run.
            if p.resolve() == out.resolve():
                continue
            z.write(p, arcname="petfinder-ai-fur-good/" + relstr)
            manifest.append({"path": relstr, "bytes": p.stat().st_size,
                             "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
            n += 1
        z.writestr("petfinder-ai-fur-good/PACK_MANIFEST.json", json.dumps(manifest, indent=2))
    print("wrote", out, round(out.stat().st_size / 1e6, 1), "MB", n, "files")
    (SUBMISSION / "PACK_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
