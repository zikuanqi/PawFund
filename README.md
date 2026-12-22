# PawFund — Turn a cute moment into a second chance

**English** · [简体中文](README.zh-CN.md)

**A working, low-cost AI fundraising studio for PetFinder.my, shelters and individual rescuers** — built for the [PetFinder.my · AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) hackathon on Kaggle.

[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/zikuanqi/pawfund-validation-notebook)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Dataset-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/zikuanqi/pawfund-processed)
[![License](https://img.shields.io/badge/Code-MIT-173F35)](LICENSE)
[![Docs](https://img.shields.io/badge/Docs-CC%20BY%204.0-F26B4D)](LICENSE-DOCS)

![PawFund cover](submission/cover.png)

## Project status

| Deliverable | Status |
| --- | --- |
| Working Flask app + trained models | ✅ In this repository, runs fully offline after install |
| Public Kaggle notebook | ✅ [zikuanqi/pawfund-validation-notebook](https://www.kaggle.com/code/zikuanqi/pawfund-validation-notebook) — run completed, `Notebook check passed` |
| Companion Kaggle dataset | ✅ [zikuanqi/pawfund-processed](https://www.kaggle.com/datasets/zikuanqi/pawfund-processed) — public, sanitised evaluation cache |
| GitHub repository | ✅ You are here: [zikuanqi/PawFund](https://github.com/zikuanqi/PawFund) |
| Kaggle submission assets | ✅ Writeup, notebook, cover, screenshots, video and metadata are in [`submission/`](submission/) |
| Live demo URL | ⏳ Pending deployment — [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) |
| YouTube walkthrough URL | ⏳ Pending upload — video + metadata ready in [`submission/`](submission/) |
| Kaggle Writeup submitted | ⏳ Not submitted — final action belongs to the entrant |

> **Simulation notice.** Checkout, donor receipts, sponsor match pools and campaign routing are **simulated**. No card details are collected and no real charge is made. Demo rescue profiles come from a small, attributed historical subset of the starter datasets — they are **not live PetFinder.my listings**. The only starter-data artefacts published through the companion dataset are anonymous OOF predictions, aggregate summaries, metrics, synthetic logs and de-identified campaign settings; no raw rows, names, descriptions, images, RescuerIDs or PetIDs are redistributed.

---

## Contents

1. [What PawFund is](#1-what-pawfund-is)
2. [The product loop](#2-the-product-loop)
3. [Screenshots](#3-screenshots)
4. [Architecture](#4-architecture)
5. [Machine learning and validation](#5-machine-learning-and-validation)
6. [Costs and margin](#6-costs-and-margin)
7. [Safety, privacy and responsible AI](#7-safety-privacy-and-responsible-ai)
8. [Quick start](#8-quick-start)
9. [Deployment](#9-deployment)
10. [Reproducing the results](#10-reproducing-the-results)
11. [Project structure](#11-project-structure)
12. [Testing](#12-testing)
13. [Kaggle submission pack](#13-kaggle-submission-pack)
14. [Limitations and next steps](#14-limitations-and-next-steps)
15. [Licences, credits and disclosure](#15-licences-credits-and-disclosure)

---

## 1. What PawFund is

PetFinder.my has helped list **230,000+ animals** and celebrate around **89,000 adoptions**, with 28,000 rescuers and shelters using the platform. Yet rescue is expensive: food, vaccinations, sterilisation and vet bills often land on individual rescuers, while a lonely “Donate Now” button rarely creates a moment of giving.

PawFund turns the moments people already enjoy — a cute pet photo, a share with friends, a small daily streak — into a gentle, traceable fundraising loop:

1. **Make**: a photo becomes a personalised collectible **Pawtrait** and a prediction of its photo appeal.
2. **Share**: friends and Packs turn tiny actions into Paws on a weekly board.
3. **Give**: context-aware ask suggestions, transparent sponsor matching and a traceable simulated receipt.
4. **Allocate**: a fair, explainable pool allocator helps limited sponsor budgets reach high-need campaigns.

The models do real work at **near-zero inference cost**: no LLM, no image-generation API, no GPU and no paid inference service sits in the request path. The project is deliberately a **working prototype** with honest validation and clearly labelled simulations, not a finished payment platform.

### Who pays, and how money would move

| Source | What they pay for | Demo behaviour | Production design |
| --- | --- | --- | --- |
| Donors | Digital gifts (RM10/20/30/50) and Pawtrait Plus (RM12) | Simulated ledger + receipt; 100% of each simulated amount mapped to the selected cause | PetFinder.my’s licensed gateway; gateway fees shown; optional donor top-up; verified rescue payouts |
| Local sponsors | Match pools / community goodwill | Invented mock brands (`Kopi & Kin Café`, `The Good Boy Bakery`); per-gift and pool caps enforced in code | Written sponsor agreement; monthly reconciliation; no implied real endorsement |
| Rescuers / shelters | Free profile and card tools | Free; no real payouts in the demo | Verified onboarding, disbursement to vetted campaigns/vet clinics |

**No real money moves in this build.** The app never asks for card fields and every receipt/checkout page carries a “Simulated · no charge” badge.

---

## 2. The product loop

- **Pawtrait Studio (`/`, `/studio/<pet_id>`)** — choose a demo rescue profile or upload your own pet photo. **PawAppeal** predicts photo appeal (1–100) and returns a practical photo tip; **Pawsonality** creates transparent template-based traits and an archetype; a browser **Canvas** engine draws a 1080×1350 card in four palettes. Free download; simulated **Pawtrait Plus** (RM12) unlocks a 2160×2700 export.
- **Packs & Paws (`/packs`)** — sharing, daily card creation, joining a Pack and simulated gifting earn Paws. Weekly leaderboard, streak, daily caps, pack switching without double counting and a mock sponsor match pool. Paws are points only — not money and not redeemable.
- **Rescue Radar (`/radar`)** — sorts demo rescue profiles by **RescueTriage**’s estimated chance of waiting 3+ months. It is decision support for better photos, shares or funding; never an adopter-facing verdict.
- **GiveWise (`studio` giving panel)** — recommends one of four pre-approved asks from context (segment, channel, photo appeal, wait-risk, affinity, sponsor match, streak, prior giving, device, weekend). All four buttons stay available; there are no countdowns, guilt levers or personalised minimums.
- **Smart Pool (`/allocator`)** — starts with an RM40 fair floor per active campaign, then adds RM5 ticks where `priority × Δlog(1 + RM/25)` is largest, capped at need. Shows equal-split comparison, weighted utility and an explainable “why it ranks here” line.
- **How it works (`/about`)** — the trust page: model cards, validation, cost assumptions, payment flow and safety notes in one place.

---

## 3. Screenshots

| Home | Pawtrait Studio |
| --- | --- |
| ![Home](submission/screenshots/01-home.png) | ![Studio](submission/screenshots/02-studio.png) |

| Simulated receipt | Packs |
| --- | --- |
| ![Receipt](submission/screenshots/03-impact.png) | ![Packs](submission/screenshots/04-packs.png) |

| Smart Pool | Rescue Radar |
| --- | --- |
| ![Smart Pool](submission/screenshots/05-smart-pool.png) | ![Rescue Radar](submission/screenshots/06-rescue-radar.png) |

![Models and validation page](submission/screenshots/07-about-models.png)

More assets — 1600×900 cover, full-page captures, the standalone Pawtrait card, the **2:42** instrumental walkthrough (original background music, no voice-over) and scene captions — are in [`submission/`](submission/).

---

## 4. Architecture

```mermaid
flowchart LR
    U[Visitor / donor] -->|photo or demo pet| F[Flask app<br/>Waitress · SQLite]
    F --> C[PawAppeal<br/>MobileNetV3-Large → PCA + stats<br/>LightGBM + Ridge]
    F --> T[RescueTriage<br/>LightGBM + text Ridge blend<br/>grouped OOF]
    F --> G[GiveWise<br/>logistic conversion × Ridge gift<br/>24 features, 4 asks]
    F --> A[Smart Pool<br/>pure-Python greedy allocator]
    F -->|SQLite| L[(users · packs · events<br/>donations · uploads)]
    C -->|photo appeal| UI[Pawtrait / Canvas card]
    T -->|wait-risk| R[Rescue Radar]
    G -->|suggested ask| D[Simulated gift]
    U -->|share, join, create| P[Packs & Paws]
    D -->|receipt / ledger| L
    G -->|expected value| S[Smart Pool priority]
```

**Runtime:** Python 3.11 · Flask 3.1 · Waitress · SQLite · Jinja templates · dependency-free JavaScript · self-hosted fonts. **ML:** scikit-learn, LightGBM, NumPy, pandas, PyTorch/torchvision only as frozen MobileNetV3-Large inference. **No external API calls at request time.**

**Storage:** one SQLite file plus per-session upload files. Uploaded images are re-encoded as JPEG (EXIF removed, max 1600 px stored, source max 9000 px, 8 MB request cap) and never listed publicly. The demo database and uploads are git-ignored.

---

## 5. Machine learning and validation

All headline results come from the reproducible pipeline and the public Kaggle notebook. Full metrics, confusion matrix, subgroup diagnostics, confidence intervals, ablations figures and model cards are in [`reports/VALIDATION.md`](reports/VALIDATION.md), [`reports/MODEL_CARDS.md`](reports/MODEL_CARDS.md) and [`notebooks/petfinder_ai_fur_good.ipynb`](notebooks/petfinder_ai_fur_good.ipynb).

### RescueTriage — adoption-wait triage

- **Data:** 14,993 historical labelled PetFinder.my Adoption Prediction profiles (`AdoptionSpeed` 0–4: same week → 6+ months / not adopted), 58,311 photos, 14,442 sentiment documents. 341 profiles have no first photo and use a zero image embedding + `has_photo` flag.
- **Inputs:** pet attributes (species, age, breed, sex, colours, size, fur, vaccination, deworming, sterilisation, health, quantity, fee, state, photo/video count), description length/keyword features, 8 Google-sentiment summary fields, rescuer/breed/state frequency counts, TF-IDF (word 1–2 grams, 32k vocab) → 48-component SVD, frozen MobileNetV3-Large 1280-d embedding → PCA 48, and 11 low-level photo statistics.
- **Models:** LightGBM regressors on tabular / tabular+text / multimodal features; a TF-IDF Ridge text model; a 5-class LightGBM whose expected ordinal score is a blend input; a simplex-weighted blend whose weights and four ordinal cut-offs are fitted cross-fitted.
- **Validation:** `StratifiedGroupKFold(5)` **grouped by `RescuerID`** so no rescuer appears in both train and validation; thresholds and blend weights are scored on a separate rescuer-grouped split. This is deliberately stricter than a shuffled split and closer to the original competition’s unseen-rescuer test set.
- **Result:** **QWK 0.415** with nested thresholds, accuracy **0.378**, macro-F1 **0.314**. Best single model: multimodal LightGBM QWK **0.402**; tabular LGBM baseline **0.384**.
- **Error analysis:** most errors are adjacent wait bands (1↔2, 2↔3, 3↔4); the rare same-week class (2.7%) is hardest. Subgroup QWK: dogs 0.426, cats 0.394, babies 0.326, seniors 0.452 (small groups have wide uncertainty). Labels are observational; a better photo may correlate with, not cause, faster adoption.

### PawAppeal — photo appeal

- **Data:** 9,912 Pawpularity photos with 1–100 score and 12 composition flags. The live model uses **only** fresh-upload inputs: MobileNetV3-Large ImageNet embedding (PCA 128) + 11 deterministic image statistics. No manual flags.
- **Models:** LightGBM and Ridge on raw scaled embeddings, blended (≈0.767 / 0.233). A flag-aware “full” variant exists only for ablation/interpretation.
- **Validation / result:** shared 5-fold CV, **RMSE 18.50** vs **20.59** dummy mean; MAE 13.64; R² 0.192. Flag-aware variant: 18.46. Error grows in the high-appeal tail (quintile RMSE 12.8 → 25.3).
- **Limits:** Pawpularity is a noisy page-view proxy, not welfare; the score is shown as an estimate with one practical photo tip, never as a verdict.

### GiveWise — contextual ask policy (synthetic benchmark)

- **Why synthetic:** the starter datasets contain no donor logs. A documented simulator (`src/pawfund/synthetic.py`, seed 2027, **200,000 sessions**) creates explicit segment, channel, appeal, wait-risk, affinity, sponsor-match, streak, prior-giving, device, weekend and randomised-ask effects. Base conversion at RM25 ≈ 6%.
- **Model:** interpretable logistic regression with explicit ask × context interactions + Ridge on log-gift, with smearing. Expected revenue per ask = predicted conversion × expected gift. A LightGBM baseline is reported for calibration comparison.
- **Validation:** 80/20 session holdout, uniform logging propensity (1/4). Brier **0.0561** (LightGBM baseline 0.0565), log-loss **0.2183** (0.2207); conditional gift mean predicted RM23.65 vs actual RM23.79.
- **Policy results:** DR **RM1.770/session**; +10.5% vs fixed RM30 and +2.9% vs best fixed RM50. **95% bootstrap CIs include zero** for both. On the simulator’s known DGP the policy achieves 99.9% of oracle. Chosen asks: RM20 4.7%, RM30 47.3%, RM50 48.1%.
- **Honest caveat:** this is a decision benchmark, **not evidence about real donors**. A live randomised pilot is required before optimising real asks.

### Smart Pool — budget deployment

- **Formula:** priority = 0.62 × RescueTriage wait-risk + 0.23 × (1 − photo appeal / 100) + 0.15 × campaign urgency. Allocate in RM5 ticks by marginal `priority × Δlog(1 + RM/25)`, with RM40 fair floor per active campaign and cap at each need.
- **Default RM800 example:** weighted utility **5.625** vs equal-split **5.604** (+0.4%); budget fully used. Unit tests cover feasibility, floors and budget monotonicity. It is a transparent planning heuristic, not a causal impact estimate.

---

## 6. Costs and margin

Planning assumptions, not audited costs. One small always-on CPU instance plus SQLite; no per-request paid APIs. At **1,000 active users/month**:

| Scenario | Monthly cost | Modelled funds | Cost as % of funds | Break-even active users |
| --- | ---: | ---: | ---: | ---: |
| Low | RM32.60 | RM248 | 13.2% | 131.5 |
| **Base** | **RM25.36** | **RM1,428** | **1.8%** | **17.8** |
| High | RM28.48 | RM2,640 | 1.1% | 10.8 |

- Base assumptions: 4.0% gift conversion × RM31.20 average gift, 1.5% Pawtrait Plus attach at RM12; hosting RM25/month, inference ≈ RM0.06 per 1,000 users, storage RM0.30.
- At 10,000 active users a larger RM60.90 instance against RM14,280 modelled funds is 0.43%.
- **Pawtrait exports happen in the visitor’s browser** (including 4K), so extra renders create no server image-generation cost.
- Full sheet: [`reports/unit_economics.csv`](reports/unit_economics.csv), [`reports/COST_AND_SAFETY.md`](reports/COST_AND_SAFETY.md), assumptions script [`scripts/cost_model.py`](scripts/cost_model.py).

---

## 7. Safety, privacy and responsible AI

- **Payments:** no real payment fields or charges; server-side amount allowlist (RM10/20/30/50), fixed server-side Plus price, idempotency token per gift, deduplicated premium purchase, per-session demo cap RM500, sponsor per-gift cap and pool cap, rate limits on payments and uploads.
- **Web:** CSRF token on POST, strict CSP, `X-Frame-Options: DENY`, `nosniff`, no third-party scripts or pixels, self-hosted fonts, `X-Robots-Tag: noindex`, secure headers.
- **Bots / abuse:** honeypot fields + minimum dwell time on uploads/payments; server-side Paws with daily caps; share reward capped at 3/day; join once/day; idempotent events.
- **Uploads:** max 8 MB, JPEG/PNG/WebP only, Pillow verify/re-encode, min 160 px, source max 9000 px, EXIF stripped, random filenames, SHA-256 dedupe per user, never publicly listed. No face recognition.
- **Privacy:** no login, email or real donor record; session cookie holds an opaque UUID/CSRF nonce; full demo database lives locally (git-ignored). See [`docs/DATA_CARD.md`](docs/DATA_CARD.md).
- **Data rules:** no live PetFinder.my website/app/production endpoint was queried or scraped. Starter data remains under its original terms; the public cache is sanitised (no raw starter rows/images/identifiers). Demo photos are 12 attributed historical profiles with edited names/descriptions; see [`app/static/demo/pets/CREDITS.md`](app/static/demo/pets/CREDITS.md).
- **Responsible modelling:** wait-risk is only for triage; GiveWise keeps all four asks available and uses no dark patterns; synthetic benchmark results are labelled with uncertainty; public notebook reports limitations alongside results.

---

## 8. Quick start

### Requirements

- Python **3.11+** (tested on Windows 11 with Python 3.11.7, CPU-only)
- `pip` and about 2 GB free disk for dependencies (PyTorch CPU is the largest)
- No Kaggle account or internet needed to run the demo

```powershell
# Windows PowerShell
cd D:\kaggle\petfinder-ai-fur-good
python -m pip install -r requirements-dev.txt
python app\app.py

# health check:
# http://127.0.0.1:5000/healthz -> {"ok": true, ...}
# app:
# http://127.0.0.1:5000/
```

Or with Docker (listens on port 7860):

```powershell
docker build -t pawfund-demo .
docker run --rm -p 7860:7860 pawfund-demo
# open http://127.0.0.1:7860/healthz
```

Optional environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `PAWFUND_SECRET_KEY` | generated in `app/.secret_key` | Flask session signing key; set in production |
| `PAWFUND_DB` | `app/data/pawfund.db` | SQLite path |
| `PAWFUND_UPLOADS` | `app/static/uploads` | Upload directory |
| `PAWFUND_HOST` / `PAWFUND_PORT` | `127.0.0.1` / `5000` (or `$PORT`) | Bind address/port |
| `PAWFUND_USE_WAITRESS` | `1` | Use Waitress instead of Flask dev server |

**30-second demo path:** Home → choose a rescue pet → view Pawtrait → switch palette → scroll to giving panel → choose RM30 → simulated gift → receipt → Packs → enter code `CAMPUS` → Smart Pool slider → About.

---

## 9. Deployment

Step-by-step instructions with smoke tests are in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md). Included artefacts:

| Target | Files | Notes |
| --- | --- | --- |
| Hugging Face Docker Space | `Dockerfile` | Listens on 7860, `/healthz`; default filesystem is ephemeral (fine for demo) |
| Render | `render.yaml` | Docker service, persistent disk at `/data`, `/healthz` |
| Fly.io | `fly.toml` | Change app name/region, create `pawfund_data` volume, set secret, deploy |
| Any Python host | `requirements.txt`, `Procfile` | `python app/app.py` reads `$PORT` |

After deploying, verify `GET /healthz`, run the 30-second path in a fresh browser, then replace the `[PUBLIC_DEMO_URL]` placeholder in [`submission/writeup.md`](submission/writeup.md) and [`submission/youtube_metadata.md`](submission/youtube_metadata.md).

---

## 10. Reproducing the results

### Raw data (retraining only; not in Git)

The starter archive is large and not redistributable here: put it under `data/raw/competition/extracted/` as `petfinder-adoption-prediction/` and `petfinder-pawpularity-score/`.

```powershell
kaggle competitions download -c petfinder-ai-fur-good -p data\raw\competition
# extract petfinder-ai-fur-good.zip into data\raw\competition\extracted\
```

### One command (≈25–35 min on a 20-thread CPU; frozen CNN embeddings dominate)

```powershell
$env:PYTHONPATH = "$PWD\src"
python scripts\run_all.py --resume
python -m pytest -q
python app\app.py
```

Individual steps (all in [`scripts/`](scripts/)):

| Step | Script | Output |
| --- | --- | --- |
| 1 | `build_tabular_features.py` | engineered adoption features + sentiment text table |
| 2 | `extract_embeddings.py --dataset both --threads 16` | frozen MobileNetV3-Large embeddings (1280-d) |
| 3 | `build_image_stats.py` | 11 deterministic photo stats |
| 4 | `export_embedder.py` | offline `mobilenet_v3_large_embedder.pt` state dict |
| 5 | `train_giving.py` | GiveWise synthetic pilot + policy metrics |
| 6 | `train_appeal.py` | PawAppeal models + metrics |
| 7 | `train_adoption.py` | RescueTriage ensemble + OOF + metrics |
| 8 | `cost_model.py` | unit-economics sheets |
| 9 | `build_demo_data.py` | 12 selected demo pets, campaigns, site digest |
| 10 | `make_figures.py`, `make_reports.py` | figures, `VALIDATION.md`, model cards, cost/safety |
| 11 | `package_processed.py`, `build_notebook.py` | sanitised Kaggle cache + public notebook source |
| 12 | `make_screenshots.py`, `make_cover.py`, `make_music.py`, `make_video.py` | gallery, cover, original instrumental music, scene captions, 2:42 video |
| 13 | `check_submission.py` | preflight checks |

Environment/version snapshot: [`reports/environment.txt`](reports/environment.txt). Reproducibility seeds: CV/PCA 42, synthetic pilot 2027, demo seed donations 11.

**Key evidence files**

- [`reports/VALIDATION.md`](reports/VALIDATION.md) — metrics, confusion matrix, subgroup errors, policy intervals, caveats
- [`reports/adoption_metrics.csv`](reports/adoption_metrics.csv), [`adoption_spec.json`](models/adoption_spec.json), and anonymised OOF predictions inside [`submission/pawfund-processed.zip`](submission/pawfund-processed.zip) (PetID removed)
- [`reports/appeal_metrics.csv`](reports/appeal_metrics.csv), [`appeal_metrics.json`](reports/appeal_metrics.json)
- [`reports/giving_metrics.json`](reports/giving_metrics.json), [`giving_policy_comparison.csv`](reports/giving_policy_comparison.csv), [`giving_logit_coefs.csv`](reports/giving_logit_coefs.csv)
- [`reports/figures/`](reports/figures/) — model comparison, confusion matrix, calibration, policy and error-tail charts
- [`reports/kaggle_publish_receipt.json`](reports/kaggle_publish_receipt.json) + [`reports/kaggle_notebook_run.log`](reports/kaggle_notebook_run.log) — published notebook/dataset verification

---

## 11. Project structure

```text
petfinder-ai-fur-good/
├─ app/                         Flask demo (templates, static CSS/JS, self-hosted fonts)
│  ├─ app.py                    routes, SQLite ledger, Packs, guardrails, upload handling
│  ├─ data/                     demo_pets.json, demo_selection.json, campaigns.json
│  ├─ templates/                base, index, studio, radar, packs, allocator, receipt, about, error
│  └─ static/
│     ├─ style.css, main.js     UI, interactions, allocation slider
│     ├─ pawtrait.js            client-side 1080×1350 / 4K Canvas renderer
│     ├─ fonts/                 Fraunces + DM Sans (SIL OFL) local woff2
│     └─ demo/pets/             12 attributed demo images + CREDITS.md
├─ src/pawfund/                 reusable ML code: features, CNN, appeal, giving, allocator, personality
├─ scripts/                     training, evaluation, packaging, screenshots, original music, video, preflight
├─ models/                      trained models, specs, offline MobileNetV3 state
├─ notebooks/                   petfinder_ai_fur_good.ipynb (executed 20-cell validation notebook)
├─ reports/                     validation, model cards, cost/safety, figures, metrics, publish receipt
├─ submission/                  Kaggle assets: writeup, cover, screenshots, video, srt, metadata, checklist
├─ docs/                        deployment, data card, official competition pages
├─ tests/                       end-to-end tests (Flask + policy + allocator)
├─ Dockerfile, render.yaml, fly.toml, Procfile
├─ requirements*.txt
├─ LICENSE (MIT), LICENSE-DOCS (CC BY 4.0)
└─ README.md, README.zh-CN.md
```

Ignored and **not pushed**: `data/raw/` (~6 GB starter data), `data/processed/` (~150 MB caches), runtime SQLite/upload files, `.secret_key`, `kaggle_upload/` staging, and the duplicate zip of the whole repo. The small sanitised [`submission/pawfund-processed.zip`](submission/pawfund-processed.zip) (~9.3 MB) **is** included because the Kaggle notebook needs it.

---

## 12. Testing

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD"
python -m pytest -q
```

Last recorded local run: **9 passed, 1 benign Pillow warning, 3:42** (CPU shared with other jobs; usually faster). Tests cover:

- public pages and `/healthz`; headers/CSP; CSRF requirement on POST
- allocation API, budget feasibility, utility vs equal split and budget monotonicity
- Pack join / Paws / leaderboard state
- simulated donation: dwell guard, success, idempotent replay, server-side amount validation
- Pawtrait Plus unlock and 4K state
- upload: MIME/image validation, EXIF stripping, max dimensions, invalid bytes
- daily share Paws cap and unknown event rejection
- AskPolicy and allocator unit checks

Extra checks used before publishing: browser console audit across all pages (no errors), mobile 390 px overflow audit (none), notebook executed with **zero error outputs** both locally and on Kaggle, and `scripts/check_submission.py` → `RESULT: PASS`. The notebook run log is archived in [`reports/kaggle_notebook_run.log`](reports/kaggle_notebook_run.log).

---

## 13. Kaggle submission pack

Everything Kaggle needs is under [`submission/`](submission/) and [`notebooks/`](notebooks/):

| Item | Location / status |
| --- | --- |
| Kaggle Writeup (1,097 words, limit 1,500) | [`submission/writeup.md`](submission/writeup.md) — notebook + GitHub links filled; **`[PUBLIC_DEMO_URL]` and `[YOUTUBE_URL]` still need real URLs** |
| Copy/paste form fields | [`submission/writeup_form_fields.md`](submission/writeup_form_fields.md) |
| Public notebook (✅ published) | [Kaggle notebook](https://www.kaggle.com/code/zikuanqi/pawfund-validation-notebook) · source [`notebooks/petfinder_ai_fur_good.ipynb`](notebooks/petfinder_ai_fur_good.ipynb) |
| Companion dataset (✅ public, sanitised) | [Kaggle dataset](https://www.kaggle.com/datasets/zikuanqi/pawfund-processed) · local [`submission/pawfund-processed.zip`](submission/pawfund-processed.zip) |
| Cover (1600×900) | [`submission/cover.png`](submission/cover.png) |
| 7 required screenshots + extras | [`submission/screenshots/`](submission/screenshots/) |
| Walkthrough video (2:42, ≤3 min; instrumental music, no voice-over) | [`submission/demo_video.mp4`](submission/demo_video.mp4) + [`demo_video.srt`](submission/demo_video.srt) + [`video_captions.json`](submission/video_captions.json) |
| YouTube title/description/chapters/tags | [`submission/youtube_metadata.md`](submission/youtube_metadata.md) |
| Step-by-step submission checklist | [`submission/SUBMISSION_CHECKLIST.md`](submission/SUBMISSION_CHECKLIST.md) |
| Automated preflight | `python scripts/check_submission.py` |

### What is left for the entrant

1. **Deploy the live demo** — follow [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md); confirm `/healthz`; put URL into `[PUBLIC_DEMO_URL]` in writeup + YouTube description.
2. **Upload the video to YouTube** (public or unlisted, not private) using [`submission/youtube_metadata.md`](submission/youtube_metadata.md) and subtitles; put URL into `[YOUTUBE_URL]`.
3. **Submit the Kaggle Writeup** — title and body from writeup, attach the published notebook under Project Files, upload cover + screenshots + video, add live demo and GitHub links; click **Submit** (saving a draft is not enough).
4. Keep the demo, notebook, dataset, repo and video online through judging. Deadline: **28 February 2027, 23:59 UTC**.

**Note on the companion dataset:** Kaggle automatically converts uploaded `.csv.gz` tabular files to plain `.csv`, so the dataset page lists `adoption_oof.csv`, `appeal_oof.csv`, `donations_synthetic.csv`. The notebook accepts both `.csv.gz` and `.csv`; its Kaggle run succeeded with zero errors. The dataset contains only anonymised OOF predictions (PetID removed), aggregate summary, metrics, synthetic logs, de-identified campaign settings and cost sheets.

---

## 14. Limitations and next steps

- **Demo data is curated historical data**, not a representative live sample; the model’s wait-risk is a triage aid, not a prediction of an individual animal’s fate.
- **AdoptionSpeed labels are coarse and observational**; richer medical/behavioural records would be needed for real shelter operations.
- **PawAppeal** is a weak-to-moderate predictor (R² ≈ 0.19) and Pawpularity is a page-view proxy. Use it for nudges, not welfare decisions.
- **GiveWise is synthetic**; real donor behaviour will differ. Run a preregistered randomised pilot with guardrails for complaints, refunds and long-term retention.
- **Smart Pool** priorities are illustrative blends; real costs must be verified by shelters/rescuers.
- **Production gaps:** real payment gateway (PCI/webhooks/refunds), KYC/verification of rescuers, payout disbursement and reconciliation, persistent multi-worker rate limiting, backups, retention/export/deletion policy and DPIA/legal review.
- **Next:** deploy public demo → YouTube walkthrough → submit Kaggle Writeup → run live pilot, recalibrate models, add shelter operations features.

---

## 15. Licences, credits and disclosure

- **Code:** MIT — see [`LICENSE`](LICENSE), copyright Zikuan Qi / PawFund contributors.
- **Documentation, original figures, card copy and evaluation outputs:** CC BY 4.0 — see [`LICENSE-DOCS`](LICENSE-DOCS).
- **Starter data:** PetFinder.my Adoption Prediction and Pawpularity datasets (via Kaggle). They remain subject to their original competition terms and are not relicensed or redistributed raw here. Demo images are a small attributed subset for hackathon demonstration; names/descriptions in the demo were edited for brevity and contact removal.
- **Pretrained weights/fonts:** MobileNetV3-Large ImageNet weights via `torchvision` (BSD); Fraunces & DM Sans via Google Fonts (SIL OFL, self-hosted).
- **AI coding assistance** was used. All results and claims were actually executed, verified and reproduced locally; synthetic and simulated parts are explicitly labelled.
- **No live PetFinder.my website, app or production endpoint was queried or scraped.**
- Competition rules and requirements snapshot: [`docs/official_competition/`](docs/official_competition/). Kaggle notebook: [zikuanqi/pawfund-validation-notebook](https://www.kaggle.com/code/zikuanqi/pawfund-validation-notebook) · Kaggle dataset: [zikuanqi/pawfund-processed](https://www.kaggle.com/datasets/zikuanqi/pawfund-processed).

**中文版：** 详见 [`README.zh-CN.md`](README.zh-CN.md)，涵盖同样的产品、模型、验证、部署、复现与提交说明。
