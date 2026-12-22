"""Capture submission gallery screenshots from the running local demo."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

from pawfund.paths import APP, SUBMISSION

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("PAWFUND_BASE_URL", "http://127.0.0.1:5000"))
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    out = SUBMISSION / "screenshots"
    out.mkdir(parents=True, exist_ok=True)
    pets = json.loads((APP / "data" / "demo_pets.json").read_text(encoding="utf-8"))["pets"]
    pet = pets[0]
    chrome = next((x for x in CHROME_CANDIDATES if Path(x).exists()), None)
    if not chrome:
        raise FileNotFoundError("Chrome/Edge executable not found")

    r = requests.get(base + "/healthz", timeout=30)
    if r.status_code != 200 or not r.json().get("ok"):
        raise RuntimeError(f"App is not healthy: {r.status_code} {r.text[:300]}")

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=chrome, headless=True,
                                    args=["--hide-scrollbars", "--force-device-scale-factor=1"])

        def new_page(width=1440, height=1000):
            ctx = browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=1,
                                      reduced_motion="reduce")
            return ctx, ctx.new_page()

        # 01 Home
        ctx, page = new_page(1440, 1000)
        page.goto(base + "/", wait_until="networkidle")
        page.wait_for_timeout(650)
        page.screenshot(path=str(out / "01-home.png"))
        page.screenshot(path=str(out / "01-home-full.png"), full_page=True)
        ctx.close()

        # 02 Studio + 03 simulated checkout receipt in the same visitor session.
        ctx, page = new_page(1440, 1080)
        page.goto(base + f"/studio/{pet['id']}", wait_until="networkidle")
        page.wait_for_selector("#pawtrait-canvas")
        page.wait_for_function(
            "() => { const c=document.getElementById('pawtrait-canvas'); if(!c) return false; "
            "const d=c.getContext('2d').getImageData(0,0,1,1).data; return d[3] > 0; }",
            timeout=30000,
        )
        page.wait_for_timeout(650)
        page.screenshot(path=str(out / "02-studio.png"))
        page.locator("#pawtrait-canvas").screenshot(path=str(out / "02-pawtrait-card.png"))
        page.locator(".giving-panel").scroll_into_view_if_needed()
        page.wait_for_timeout(350)
        page.locator('[data-donate-form] .amount-chip[data-amount="30"]').click()
        page.locator('[data-donate-form] input[name="display_name"]').fill("Aisyah")
        page.wait_for_timeout(500)
        page.locator('[data-donate-form] button[type="submit"]').click()
        page.wait_for_url("**/receipt/**", timeout=20000)
        page.wait_for_load_state("networkidle")
        page.evaluate("() => document.querySelectorAll('.flash').forEach(e => e.remove())")
        page.wait_for_timeout(350)
        page.screenshot(path=str(out / "03-impact.png"), full_page=False)
        page.screenshot(path=str(out / "03-impact-full.png"), full_page=True)
        ctx.close()

        # 04 Packs after joining through the real form.
        ctx, page = new_page(1440, 1000)
        page.goto(base + "/packs", wait_until="networkidle")
        page.locator('form[action="/packs/join"] input[name="code"]').fill("CAMPUS")
        page.wait_for_timeout(450)
        page.locator('form[action="/packs/join"] button[type="submit"]').click()
        page.wait_for_url("**/packs", timeout=20000)
        page.wait_for_load_state("networkidle")
        page.evaluate("() => document.querySelectorAll('.flash').forEach(e => e.remove())")
        page.wait_for_timeout(350)
        page.screenshot(path=str(out / "04-packs.png"))
        page.screenshot(path=str(out / "04-packs-full.png"), full_page=True)
        ctx.close()

        # 05 Smart Pool at its default budget and a moved slider.
        ctx, page = new_page(1440, 1120)
        page.goto(base + "/allocator", wait_until="networkidle")
        page.evaluate("() => window.scrollTo(0, document.querySelector('#pool-lab').getBoundingClientRect().top + window.scrollY - 106)")
        page.wait_for_timeout(300)
        page.locator('[data-allocator-range]').evaluate(
            "(el) => { el.value = 800; el.dispatchEvent(new Event('input', {bubbles:true})); }"
        )
        page.wait_for_timeout(900)
        page.screenshot(path=str(out / "05-smart-pool.png"), full_page=False)
        ctx.close()

        # 06 Radar (dogs for a tighter grid).
        ctx, page = new_page(1440, 1220)
        page.goto(base + "/radar?species=dog", wait_until="networkidle")
        page.evaluate("() => window.scrollTo(0, document.querySelector('#radar-list').getBoundingClientRect().top + window.scrollY - 106)")
        page.wait_for_timeout(500)
        page.screenshot(path=str(out / "06-rescue-radar.png"), full_page=False)
        ctx.close()

        # 07 About — models section.
        ctx, page = new_page(1440, 1000)
        page.goto(base + "/about", wait_until="networkidle")
        page.evaluate("() => window.scrollTo(0, document.querySelector('#models').getBoundingClientRect().top + window.scrollY - 103)")
        page.wait_for_timeout(450)
        page.screenshot(path=str(out / "07-about-models.png"))
        ctx.close()
        browser.close()
    print("screenshots written to", out)
    for f in sorted(out.glob("*.png")):
        print(f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
