"""Validate the submission pack before the user uploads it to Kaggle."""

from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image

from pawfund.paths import ROOT, SUBMISSION


REQUIRED = [
    "writeup.md",
    "cover.png",
    "demo_video.mp4",
    "youtube_metadata.md",
    "SUBMISSION_CHECKLIST.md",
    "writeup_form_fields.md",
    "demo_video.srt",
    "pawfund-processed.zip",
    "screenshots/01-home.png",
    "screenshots/02-studio.png",
    "screenshots/03-impact.png",
    "screenshots/04-packs.png",
    "screenshots/05-smart-pool.png",
    "screenshots/06-rescue-radar.png",
    "screenshots/07-about-models.png",
]


def words(text: str) -> int:
    return len(re.findall(r"\b[\w’'-]+\b", text, flags=re.UNICODE))


def main():
    ok = True
    print("PawFund submission check")
    print("=" * 24)
    for rel in REQUIRED:
        p = SUBMISSION / rel
        exists = p.exists() and p.stat().st_size > 500
        print(("PASS" if exists else "MISS"), rel, p.stat().st_size if p.exists() else 0)
        ok &= exists

    wu = SUBMISSION / "writeup.md"
    if wu.exists():
        text = wu.read_text(encoding="utf-8")
        n = words(text)
        # A conservative count including link labels/URLs; Kaggle limit is 1,500.
        print(f"writeup words: {n} (limit 1500) ->", "PASS" if n <= 1500 else "FAIL")
        ok &= n <= 1500
        for placeholder in sorted(set(re.findall(r"\[(?:PUBLIC_DEMO_URL|GITHUB_URL|KAGGLE_NOTEBOOK_URL|YOUTUBE_URL|[A-Z][A-Z0-9_]{3,})\]", text))):
            print("PLACEHOLDER", placeholder, "— replace after deploying/uploading")

    nb = ROOT / "notebooks" / "petfinder_ai_fur_good.ipynb"
    if nb.exists():
        try:
            nbj = json.loads(nb.read_text(encoding="utf-8"))
            n_cells = len(nbj.get("cells", []))
            code_cells = sum(1 for c in nbj.get("cells", []) if c.get("cell_type") == "code")
            print(f"notebook: PASS ({n_cells} cells, {code_cells} code)")
        except Exception as e:
            print("notebook: FAIL", e); ok = False
    else:
        print("notebook: MISS"); ok = False

    cov = SUBMISSION / "cover.png"
    if cov.exists():
        with Image.open(cov) as im:
            print("cover", im.size, "PASS" if min(im.size) >= 900 else "WARN (small)")
            ok &= min(im.size) >= 900
    for rel in REQUIRED:
        if rel.startswith("screenshots/") and (SUBMISSION / rel).exists():
            with Image.open(SUBMISSION / rel) as im:
                if min(im.size) < 900:
                    print("WARN screenshot small", rel, im.size)

    vid = SUBMISSION / "demo_video.mp4"
    if vid.exists():
        try:
            import subprocess
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
            probe = subprocess.run([ff, "-i", str(vid)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            text = probe.stderr.decode("utf-8", "ignore")
            m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", text)
            dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0
            vm = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", text)
            w, h = (int(vm.group(1)), int(vm.group(2))) if vm else (0, 0)
            good = 0 < dur <= 180 and min(w, h) >= 720
            print(f"video: {dur:.1f}s, {w}x{h} ->", "PASS" if good else "FAIL")
            ok &= good
        except Exception as e:
            print("video check error", e)

    # Very small leak guard: catch accidental paste of the Kaggle access token.
    token_file = Path.home() / ".kaggle" / "access_token"
    if token_file.exists():
        token = token_file.read_text(encoding="utf-8").strip()
        hits = []
        for p in list(ROOT.rglob("*.py")) + list(ROOT.rglob("*.md")) + list(ROOT.rglob("*.json")) + list(ROOT.rglob("*.ipynb")):
            if "data\\raw" in str(p) or "data/raw" in str(p):
                continue
            try:
                if token and token in p.read_text(encoding="utf-8", errors="ignore"):
                    hits.append(str(p))
            except Exception:
                pass
        print("secret scan:", "PASS" if not hits else f"FAIL {hits[:3]}")
        ok &= not hits

    print("=" * 24)
    print("RESULT:", "PASS" if ok else "INCOMPLETE / FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
