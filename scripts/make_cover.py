"""Compose the 1600×900 submission cover from the rendered Pawtrait card."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

from pawfund.paths import APP, REPORTS, SUBMISSION

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main():
    card = SUBMISSION / "screenshots" / "02-pawtrait-card.png"
    if not card.exists():
        raise FileNotFoundError("Run scripts/make_screenshots.py first")
    # Embed fonts so file:// page can use the same brand typography.
    fonts_css = (APP / "static" / "fonts.css").read_text(encoding="utf-8")
    for font in (APP / "static" / "fonts").glob("*.woff2"):
        fonts_css = fonts_css.replace("fonts/" + font.name, data_uri(font, "font/woff2"))
    logo = (APP / "static" / "favicon.svg").read_text(encoding="utf-8")
    logo_uri = "data:image/svg+xml;base64," + base64.b64encode(logo.encode("utf-8")).decode("ascii")
    card_uri = data_uri(card, "image/png")
    metrics = json.loads((REPORTS / "making_metrics_for_site.json").read_text(encoding="utf-8"))
    qwk = metrics.get("qwk") or 0.0
    rmse = metrics.get("appeal_rmse") or 0.0
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
{fonts_css}
*{{box-sizing:border-box}} html,body{{margin:0;width:1600px;height:900px;overflow:hidden}}
body{{font-family:"DM Sans",Arial,sans-serif;background:#fbf4e8;color:#173f35;position:relative}}
.bg{{position:absolute;inset:0;background:
radial-gradient(circle at 83% 35%, #cde8d5 0 25%, transparent 25.2%),
radial-gradient(circle at 97% 92%, #f4c95d 0 14%, transparent 14.2%),
linear-gradient(128deg,#fcf5e9 0%,#fbf1e2 56%,#f3e7d7 100%)}}
.dots{{position:absolute;inset:0;opacity:.35;background-image:radial-gradient(rgba(23,63,53,.18) 1.3px,transparent 1.4px);background-size:26px 26px;
mask-image:linear-gradient(110deg,transparent 35%,#000 100%,transparent)}}
.ribbon{{position:absolute;top:0;left:0;right:0;height:42px;background:#123a31;color:#f8ecd8;display:flex;align-items:center;justify-content:center;font-size:15px;letter-spacing:.01em}}
.ribbon b{{color:#ffd88c;margin-right:7px}}
.brand{{position:absolute;left:70px;top:76px;display:flex;align-items:center;gap:13px}}
.brand img{{width:53px;height:53px}} .brand .word{{font-family:"Fraunces",Georgia,serif;font-size:43px;font-weight:700;letter-spacing:-.04em;line-height:1}}
.brand .word span{{color:#f26b4d}} .brand small{{font-size:13px;color:#597064;line-height:1.25;margin-left:2px;width:62px}}
.eyebrow{{position:absolute;left:74px;top:168px;text-transform:uppercase;letter-spacing:.15em;font-size:16px;font-weight:700;color:#d45236}}
.headline{{position:absolute;left:66px;top:204px;width:1030px;font-family:"Fraunces",Georgia,serif;font-weight:600;font-size:106px;line-height:.98;letter-spacing:-.046em}}
.headline em{{font-weight:500;color:#f26b4d}}
.sub{{position:absolute;left:74px;top:520px;width:730px;font-size:26px;line-height:1.45;color:#486258}}
.chips{{position:absolute;left:74px;top:648px;display:flex;gap:12px;flex-wrap:wrap}}
.chip{{background:#fffaf0;border:1px solid rgba(23,63,53,.14);border-radius:99px;padding:12px 20px;font-size:19px;font-weight:700;box-shadow:0 8px 20px rgba(55,42,25,.07)}}
.chip b{{color:#d45236}}
.card-wrap{{position:absolute;right:110px;top:118px;width:452px;transform:rotate(3.8deg);border-radius:24px;overflow:hidden;
box-shadow:0 34px 55px rgba(50,35,18,.28), 0 0 0 10px #fffaf0}}
.card-wrap img{{display:block;width:100%}}
.float{{position:absolute;background:#173f35;color:#fff8ea;border-radius:16px;padding:13px 18px;font-size:18px;font-weight:700;line-height:1.25;box-shadow:0 13px 26px rgba(20,45,36,.22);transform:rotate(-5deg)}}
.float small{{display:block;font-size:12px;font-weight:500;color:#bcd5c5;margin-top:3px}}
.float.one{{right:53px;top:124px;background:#fffaf0;color:#173f35;transform:rotate(6deg);border:1px solid rgba(23,63,53,.12)}}
.float.two{{right:490px;bottom:118px;transform:rotate(4deg);background:#f4c95d;color:#173f35}}
.float.three{{right:55px;bottom:55px;background:#f26b4d;transform:rotate(-3deg)}}
.foot{{position:absolute;left:74px;bottom:50px;font-size:17px;color:#577166;display:flex;align-items:center;gap:17px}}
.foot .dot{{width:7px;height:7px;border-radius:50%;background:#f26b4d}}
.foot b{{color:#173f35}}
.paw{{position:absolute;left:900px;top:654px;width:145px;height:145px;border-radius:50%;border:2px dashed rgba(23,63,53,.2);display:flex;align-items:center;justify-content:center;transform:rotate(-14deg);font-size:59px;opacity:.55}}
</style></head><body>
<div class="bg"></div><div class="dots"></div>
<div class="ribbon"><b>✦</b> PetFinder.my · AI Fur Good 2027 · Working prototype</div>
<div class="brand"><img src="{logo_uri}"><span class="word">pawfund<span>.</span></span><small>for<br>PetFinder.my</small></div>
<div class="eyebrow">Cute → care, in three tiny beats</div>
<div class="headline">Turn a cute moment<br>into a <em>second chance.</em></div>
<div class="sub">Make a free Pawtrait, share it with your pack, and send a meal to a rescue animal. Low-cost ML for PetFinder.my, shelters and rescuers.</div>
<div class="chips"><span class="chip"><b>QWK {qwk:.3f}</b> adoption-wait model</span><span class="chip"><b>RMSE {rmse:.2f}</b> photo appeal</span><span class="chip"><b>≈RM25/mo</b> hosting</span></div>
<div class="paw">🐾</div>
<div class="card-wrap"><img src="{card_uri}"></div>
<div class="float one">0 paid AI API calls<small>3 tiny classical models · CPU only</small></div>
<div class="float two">Packs · streaks · sponsor match<small>tiny acts → shared momentum</small></div>
<div class="float three">Pawtrait Plus · RM12<small>4K keepsake, zero marginal cost</small></div>
<div class="foot"><b>PawFund</b><span class="dot"></span> Working demo · real validation · simulated payments <span class="dot"></span> Not live listings</div>
</body></html>"""
    html_path = SUBMISSION / "cover_work.html"
    html_path.write_text(html, encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=1)
        page.goto(html_path.as_uri(), wait_until="load")
        page.wait_for_timeout(700)
        page.screenshot(path=str(SUBMISSION / "cover.png"))
        browser.close()
    print("cover written", SUBMISSION / "cover.png", (SUBMISSION / "cover.png").stat().st_size)


if __name__ == "__main__":
    main()
