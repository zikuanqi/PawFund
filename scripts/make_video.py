"""Record the narrated 2.5-minute product walkthrough with Playwright + ffmpeg."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import shutil
import subprocess
import time
import wave
from pathlib import Path
from urllib.parse import urlparse

import imageio_ffmpeg
import numpy as np
import requests
from PIL import Image
from playwright.sync_api import sync_playwright

from pawfund.paths import APP, SUBMISSION

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 1440, 900
FPS = 30


def sh(cmd, **kw):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)
    if r.returncode != 0:
        raise RuntimeError("command failed: " + " ".join(map(str, cmd)) + "\n" + r.stderr.decode("utf-8", "ignore")[-2000:])
    return r


CURSOR_JS = r"""
() => {
  if (document.getElementById('demo-cursor')) return;
  const style = document.createElement('style');
  style.textContent = `#demo-cursor{position:fixed;left:-100px;top:-100px;width:24px;height:24px;border-radius:50%;background:rgba(242,107,77,.30);border:3px solid #f26b4d;box-shadow:0 3px 10px rgba(20,40,30,.25);pointer-events:none;z-index:2147483647;transform:translate(-50%,-50%);transition:background .12s,width .12s,height .12s;} #demo-cursor.down{background:rgba(244,201,93,.55);width:31px;height:31px;}`;
  document.head.appendChild(style);
  const c = document.createElement('div'); c.id='demo-cursor'; document.body.appendChild(c);
  window.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
  window.addEventListener('mousedown', () => c.classList.add('down'), true);
  window.addEventListener('mouseup', () => c.classList.remove('down'), true);
}
"""


def install(page):
    page.evaluate(CURSOR_JS)


def move(page, selector, pause=220):
    loc = page.locator(selector).first
    try:
        loc.scroll_into_view_if_needed(timeout=5000)
    except Exception:
        pass
    try:
        box = loc.bounding_box()
        if box:
            page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=18)
    except Exception:
        pass
    page.wait_for_timeout(pause)
    return loc


def click(page, selector, pause=300):
    loc = move(page, selector, pause=120)
    loc.click()
    page.wait_for_timeout(pause)


def scroll_to(page, selector, offset=105, pause=500):
    page.evaluate(
        "(args) => window.scrollTo({top: document.querySelector(args.selector).getBoundingClientRect().top + window.scrollY - args.offset, behavior: 'smooth'})",
        {"selector": selector, "offset": offset},
    )
    page.wait_for_timeout(pause)


def wait_until(start, target):
    left = target - (time.time() - start)
    if left > 0:
        time.sleep(left)


def leading_blank(webm: Path) -> float:
    """Measure leading white-page frames (Playwright starts recording before load)."""
    tmp = Path(tempfile.mkdtemp(prefix="pf_blank_"))
    try:
        subprocess.run([FFMPEG, "-y", "-i", str(webm), "-t", "5", "-vf", "fps=5,scale=160:-1", str(tmp / "f_%03d.png")],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        for i, p in enumerate(sorted(tmp.glob("*.png"))):
            a = np.asarray(Image.open(p).convert("RGB"))
            if float(a.std()) > 8:
                return max(0.0, i / 5.0 - 0.15)
        return 0.0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def scene_home(page, base, target):
    start = time.time()
    page.goto(base + "/", wait_until="networkidle")
    install(page)
    page.mouse.move(1080, 440, steps=20)
    page.wait_for_timeout(1400)
    move(page, ".hero-ctas .btn-coral", pause=600)
    page.mouse.wheel(0, 620)
    page.wait_for_timeout(1200)
    scroll_to(page, ".upload-panel", 110, 700)
    move(page, ".upload-drop", 800)
    page.mouse.wheel(0, 660)
    page.wait_for_timeout(900)
    scroll_to(page, ".how-grid", 115, 700)
    move(page, ".how-card-three", 700)
    page.mouse.wheel(0, 580)
    page.wait_for_timeout(600)
    wait_until(start, target - 0.2)


def scene_studio(page, base, target):
    start = time.time()
    page.goto(base + "/studio/sunday", wait_until="networkidle")
    install(page)
    page.wait_for_selector("#pawtrait-canvas")
    page.wait_for_function("() => { const c=document.getElementById('pawtrait-canvas'); return c && c.getContext('2d').getImageData(0,0,1,1).data[3] > 0; }", timeout=30000)
    page.wait_for_timeout(1000)
    move(page, "#pawtrait-canvas", pause=1400)
    click(page, '[data-paw-style="mint"]', pause=1300)
    click(page, '[data-paw-style="lilac"]', pause=1300)
    click(page, '[data-paw-style="sunbeam"]', pause=900)
    page.mouse.wheel(0, 590)
    page.wait_for_timeout(900)
    scroll_to(page, ".giving-panel", 112, 700)
    move(page, '[data-amount="30"]', pause=700)
    move(page, '[data-amount="50"]', pause=700)
    move(page, '[data-amount="20"]', pause=700)
    page.mouse.wheel(0, 280)
    page.wait_for_timeout(700)
    wait_until(start, target - 0.2)


def scene_give(page, base, target):
    start = time.time()
    page.goto(base + "/studio/sunday", wait_until="networkidle")
    install(page)
    page.wait_for_selector("#pawtrait-canvas")
    page.wait_for_timeout(700)
    scroll_to(page, ".giving-panel", 112, 800)
    click(page, '[data-donate-form] .amount-chip[data-amount="30"]', pause=700)
    inp = move(page, '[data-donate-form] input[name="display_name"]', pause=200)
    inp.fill("Aisyah")
    page.wait_for_timeout(700)
    click(page, '[data-donate-form] button[type="submit"]', pause=700)
    page.wait_for_url("**/receipt/**", timeout=25000)
    install(page)
    page.wait_for_load_state("networkidle")
    page.evaluate("() => document.querySelectorAll('.flash').forEach(e => e.remove())")
    page.wait_for_timeout(700)
    move(page, ".receipt-card", pause=900)
    page.mouse.wheel(0, 260)
    page.wait_for_timeout(800)
    page.mouse.wheel(0, -350)
    page.wait_for_timeout(700)
    move(page, ".receipt-actions .btn-coral", pause=900)
    wait_until(start, target - 0.2)


def scene_packs(page, base, target):
    start = time.time()
    page.goto(base + "/packs", wait_until="networkidle")
    install(page)
    move(page, ".packs-hero .btn-coral", pause=800)
    page.mouse.wheel(0, 560)
    page.wait_for_timeout(700)
    scroll_to(page, "form[action='/packs/join']", 230, 900)
    inp = move(page, 'form[action="/packs/join"] input[name="code"]', pause=200)
    inp.fill("CAMPUS")
    page.wait_for_timeout(600)
    click(page, 'form[action="/packs/join"] button[type="submit"]', pause=700)
    page.wait_for_url("**/packs", timeout=20000)
    install(page)
    page.wait_for_load_state("networkidle")
    page.evaluate("() => document.querySelectorAll('.flash').forEach(e => e.remove())")
    page.wait_for_timeout(800)
    move(page, ".pack-row.is-yours", pause=1000)
    page.mouse.wheel(0, 300)
    page.wait_for_timeout(800)
    move(page, ".how-paws-card", pause=800)
    wait_until(start, target - 0.2)


def scene_radar(page, base, target):
    start = time.time()
    page.goto(base + "/radar", wait_until="networkidle")
    install(page)
    page.wait_for_timeout(700)
    move(page, ".filter-tabs a:nth-child(3)", pause=400)
    page.mouse.wheel(0, 560)
    page.wait_for_timeout(1000)
    move(page, ".radar-card:nth-child(2) .radar-card-foot .btn", pause=800)
    page.mouse.wheel(0, 450)
    page.wait_for_timeout(1000)
    page.mouse.wheel(0, -620)
    page.wait_for_timeout(700)
    click(page, ".filter-tabs a:nth-child(2)", pause=700)   # Dogs
    install(page)
    page.wait_for_timeout(900)
    page.mouse.wheel(0, 520)
    page.wait_for_timeout(900)
    move(page, ".radar-card:nth-child(1) .radar-photo", pause=700)
    wait_until(start, target - 0.2)


def scene_pool(page, base, target):
    start = time.time()
    page.goto(base + "/allocator", wait_until="networkidle")
    install(page)
    page.wait_for_timeout(700)
    page.mouse.wheel(0, 500)
    page.wait_for_timeout(600)
    scroll_to(page, "#pool-lab", 95, 800)
    slider = move(page, "#budget-range", pause=300)
    slider.evaluate("(el) => { el.value = 1000; el.dispatchEvent(new Event('input', {bubbles:true})); }")
    page.wait_for_timeout(1100)
    slider.evaluate("(el) => { el.value = 350; el.dispatchEvent(new Event('input', {bubbles:true})); }")
    page.wait_for_timeout(900)
    slider.evaluate("(el) => { el.value = 800; el.dispatchEvent(new Event('input', {bubbles:true})); }")
    page.wait_for_timeout(1000)
    page.mouse.wheel(0, 430)
    page.wait_for_timeout(800)
    move(page, ".pool-card:nth-child(1) .pool-bars", pause=800)
    page.mouse.wheel(0, 330)
    page.wait_for_timeout(700)
    move(page, ".pool-notes", pause=700)
    wait_until(start, target - 0.2)


def scene_wrap(page, base, target):
    start = time.time()
    page.goto(base + "/about", wait_until="networkidle")
    install(page)
    page.wait_for_timeout(600)
    scroll_to(page, "#models", 100, 800)
    move(page, ".model-detail-card:nth-of-type(1) .model-hero-metric", pause=800)
    page.mouse.wheel(0, 410)
    page.wait_for_timeout(800)
    move(page, ".model-detail-card:nth-of-type(2) .model-hero-metric", pause=800)
    page.mouse.wheel(0, 550)
    page.wait_for_timeout(700)
    move(page, ".model-detail-card:nth-of-type(3) .model-hero-metric", pause=700)
    scroll_to(page, "#costs", 100, 700)
    move(page, ".unit-scenarios", pause=800)
    page.mouse.wheel(0, 380)
    page.wait_for_timeout(700)
    page.goto(base + "/", wait_until="networkidle")
    install(page)
    page.wait_for_timeout(700)
    move(page, ".hero-ctas .btn-coral", pause=1000)
    page.wait_for_timeout(700)
    wait_until(start, target - 0.2)


SCENES = {
    "01_home": scene_home, "02_studio": scene_studio, "03_give": scene_give,
    "04_packs": scene_packs, "05_radar": scene_radar, "06_pool": scene_pool, "07_wrap": scene_wrap,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:5050")
    ap.add_argument("--only", default="", help="debug: record only one scene id")
    ap.add_argument("--assemble-only", action="store_true", help="re-use already recorded raw clips")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    work = SUBMISSION / "demo_video_work"
    audio_dir = work / "audio"
    raw_dir = work / "raw"; raw_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = work / "clips"; clips_dir.mkdir(parents=True, exist_ok=True)
    timings = json.loads((audio_dir / "timings.json").read_text(encoding="utf-8"))["scenes"]
    if requests.get(base + "/healthz", timeout=30).status_code != 200:
        raise RuntimeError("App not healthy")

    if not args.assemble_only:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True, args=["--hide-scrollbars"])
            for sc in timings:
                if args.only and sc["id"] != args.only:
                    continue
                target = float(sc["duration"]) + 0.7
                sdir = raw_dir / sc["id"]
                if sdir.exists():
                    shutil.rmtree(sdir)
                sdir.mkdir(parents=True)
                ctx = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=1,
                                          reduced_motion="reduce", record_video_dir=str(sdir),
                                          record_video_size={"width": W, "height": H})
                page = ctx.new_page()
                t0 = time.time()
                SCENES[sc["id"]](page, base, target)
                video = page.video
                ctx.close()
                webm = Path(video.path())
                print(sc["id"], "recorded", round(time.time() - t0, 1), "target", round(target, 1), webm.name, flush=True)
            browser.close()

    # Assemble per-scene audio and video to exact target lengths.
    audio_parts = []
    video_parts = []
    for sc in timings:
        sid = sc["id"]
        target = float(sc["duration"]) + 0.7
        wav = Path(sc["wav"])
        apart = clips_dir / f"{sid}_audio.wav"
        sh([FFMPEG, "-y", "-i", str(wav), "-af", "aresample=44100,adelay=400:all=1,apad=pad_dur=0.3",
            "-t", f"{target:.3f}", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(apart)])
        audio_parts.append(apart)
        sdir = raw_dir / sid
        webms = list(sdir.glob("*.webm"))
        if not args.only:
            if len(webms) != 1:
                raise RuntimeError(f"expected one webm in {sdir}, got {webms}")
            vpart = clips_dir / f"{sid}.mp4"
            trim_start = leading_blank(webms[0])
            if sid == "01_home":
                trim_start = max(trim_start, 2.85)
            vf = (f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=decrease,"
                  f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=0xfbf6ec,tpad=stop_mode=clone:stop_duration=4")
            sh([FFMPEG, "-y", "-ss", f"{trim_start:.3f}", "-i", str(webms[0]), "-an", "-vf", vf, "-t", f"{target:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", str(vpart)])
            video_parts.append(vpart)
            print(sid, "trim_start", round(trim_start, 2), "s", flush=True)

    if args.only:
        print("debug scene recorded without final assembly")
        return
    # Concatenate audio WAVs losslessly.
    out_audio = work / "narration.wav"
    params = None
    with wave.open(str(out_audio), "wb") as out:
        for part in audio_parts:
            with wave.open(str(part), "rb") as w:
                if params is None:
                    params = w.getparams()
                    out.setparams(params)
                out.writeframes(w.readframes(w.getnframes()))
    concat_txt = work / "video_concat.txt"
    concat_txt.write_text("\n".join("file '" + str(p.resolve()).replace("\\", "/").replace("'", "'\\''") + "'" for p in video_parts) + "\n", encoding="utf-8")
    final = SUBMISSION / "demo_video.mp4"
    sh([FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-i", str(out_audio),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-ar", "44100",
        "-shortest", "-movflags", "+faststart", str(final)])
    probe = subprocess.run([FFMPEG, "-i", str(final)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    import re
    txt = probe.stderr.decode("utf-8", "ignore")
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", txt)
    dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else -1
    print("FINAL", final, "duration", round(dur, 2), "s", "size", final.stat().st_size // 1024, "KB")

    # Chapter list for YouTube metadata.
    t = 0.0; chapters = []
    for sc in timings:
        mm, ss = divmod(int(round(t)), 60)
        chapters.append(f"{mm:02d}:{ss:02d} {sc['title']}")
        t += float(sc["duration"]) + 0.7
        (work / "chapters.txt").write_text("\n".join(chapters) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
