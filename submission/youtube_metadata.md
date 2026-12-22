# YouTube upload metadata

**Video file:** `demo_video.mp4` (2:42, 1440×900, H.264, AAC stereo, original instrumental background music — no voice-over)
**Subtitle file:** `demo_video.srt`

## Title (under 100 characters)

PawFund — turn a cute moment into a second chance | PetFinder.my AI Fur Good demo

## Description

PawFund is a working, low-cost digital fundraising studio for PetFinder.my, shelters and rescuers: make a free Pawtrait, share it with your Pack, meet a rescue pet who may wait longer, and send a fair simulated gift.

This is a hackathon demo for PetFinder.my — AI Fur Good. **Payments are simulated** and pet profiles are a small, attributed historical subset of the starter datasets — not live PetFinder.my listings. No live website or production endpoint was queried or scraped.

Live demo: [PUBLIC_DEMO_URL]
Code: https://github.com/zikuanqi/PawFund
Public notebook: https://www.kaggle.com/code/zikuanqi/pawfund-validation-notebook

Chapters
00:00 A tiny act, a real meal
00:17 Pawtrait Studio
00:42 GiveWise and the simulated receipt
01:08 Packs and weekly Paws
01:32 Rescue Radar
01:52 Smart Pool
02:15 Lean, honest, ready to try

What is real in this build
• PawAppeal: frozen MobileNetV3-Large + LightGBM/Ridge photo-appeal model (5-fold RMSE 18.50 vs 20.59 dummy mean).
• RescueTriage: rescuer-grouped 5-fold CV adoption-wait model, nested-threshold QWK 0.415.
• GiveWise: logistic + Ridge ask policy trained on 200,000 documented synthetic sessions — a decision benchmark, not field evidence.
• Smart Pool: transparent greedy allocator with an RM40 fair floor and capped needs.
• Working card download (1080×1350 free / 2160×2700 Plus), SQLite ledger, Packs, rate limits, CSRF/CSP, upload checks, EXIF stripping and tests.

What is simulated
• Checkout, donor receipts, sponsor match pools and campaign routing. No card fields are collected and no real charge is made.
• Mock sponsor brands (Kopi & Kin Café, The Good Boy Bakery) are invented.

Data credits
PetFinder.my Adoption Prediction starter dataset (14,993 labelled historical profiles) and PetFinder.my Pawpularity starter dataset (9,912 photos). Demo subset names/descriptions are edited for brevity and contact removal; source PetIDs are recorded in the project. MobileNetV3-Large ImageNet weights via torchvision; Fraunces and DM Sans via Google Fonts (SIL OFL).

Licences
Code MIT · documentation CC BY 4.0 · starter datasets remain with their original owners. The background music is an original instrumental track synthesised locally with NumPy; no voice-over and no third-party samples.

## Tags (comma separated)

PetFinder.my, AI Fur Good, Kaggle, pet adoption, animal rescue, fundraising, machine learning, LightGBM, computer vision, Pawpularity, adoption prediction, nonprofit technology, edge AI, Python, Flask

## Category / language

Science & Technology · English (US) · not made for kids

## Visibility / upload settings

Upload as Public or Unlisted (not Private) so judges can watch without requesting access. Keep the video online through judging (winners expected 30 April 2027). Add `demo_video.srt` under Subtitles (English). The captions are scene-level (7 cues, one per scene) and carry the key points alongside the music.

## Thumbnail

Use `cover.png` from the submission pack.

## Credits / disclosure

The music-only video uses an **original instrumental background track** synthesised locally by `scripts/make_music.py` (94 BPM, C major, no samples, no voice-over). All visuals are screen recordings of the PawFund demo built for this hackathon; no third-party footage was used.
