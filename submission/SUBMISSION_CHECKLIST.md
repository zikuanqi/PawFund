# Kaggle submission checklist (nothing has been submitted for you)

Competition: **PetFinder.my — AI Fur Good**
Deadline: **28 February 2027, 23:59 UTC**. One Writeup per team. The final
submission is the *submitted* Kaggle Writeup; unsubmitted drafts are not judged.

## What is already prepared

- [x] Working Flask demo with simulated checkout, SQLite ledger, Packs, Smart Pool, models and tests.
- [x] Public-ready reproducible notebook source: `notebooks/petfinder_ai_fur_good.ipynb`.
- [x] Public Kaggle notebook published and run completed: https://www.kaggle.com/code/zikuanqi/pawfund-validation-notebook (`Notebook check passed`).
- [x] Sanitized companion Kaggle dataset published: https://www.kaggle.com/datasets/zikuanqi/pawfund-processed.
- [x] Public GitHub repository published: https://github.com/zikuanqi/PawFund (detailed English + Chinese README).
- [x] English Writeup within the 1,500-word limit: `submission/writeup.md`.
- [x] 1600×900 cover: `submission/cover.png`.
- [x] Seven product screenshots: `submission/screenshots/01-home.png` … `07-about-models.png`.
- [x] Walkthrough video under 3 minutes: `submission/demo_video.mp4`.
- [x] YouTube title, description, chapters and credits: `submission/youtube_metadata.md`.
- [x] Model validation reports/figures, model cards, data card, cost & safety notes in `reports/` and `docs/`.
- [x] Code licence MIT (`LICENSE`), documentation CC BY 4.0 (`LICENSE-DOCS`); data credits documented.
- [x] Automated submission check: `python scripts/check_submission.py`.

## What you need to do (about 30–45 minutes)

1. **Read the short guidance** in `README.zh-CN.md` (or `README.md`) and `docs/DEPLOYMENT.md`. The demo is deliberately simulated and labels this everywhere.
2. **Deploy the live demo** (easiest: public Hugging Face Docker Space; alternatives: Render blueprint or Fly.io).
   - Confirm `https://<your-url>/healthz` returns `{"ok": true, ...}`.
   - Run the smoke path: home → Pawtrait Studio → choose a pet → card → simulated gift → receipt → Packs → Smart Pool → About.
   - Replace the `[PUBLIC_DEMO_URL]` placeholders in `submission/writeup.md` and `submission/youtube_metadata.md` (and any optional writeup extras) with the public URL.
3. **GitHub repository — already done (no action needed).**
   - Public repository: https://github.com/zikuanqi/PawFund — includes the application, models, notebook, reports and submission assets with detailed English [`README.md`](../README.md) and Chinese [`README.zh-CN.md`](../README.zh-CN.md).
   - Raw starter data, processed caches, runtime DB/uploads and secrets are git-ignored. The GitHub link is already filled in `submission/writeup.md`.
4. **Notebook & dataset — already done (no action needed).**
   - Public notebook: https://www.kaggle.com/code/zikuanqi/pawfund-validation-notebook — executed successfully; log ends with `Notebook check passed`.
   - Public companion dataset: https://www.kaggle.com/datasets/zikuanqi/pawfund-processed — sanitized evaluation cache; Kaggle auto-converted `.csv.gz` tables to `.csv`, and the notebook handles both.
   - The notebook link is already filled in `submission/writeup.md`. If you edit the notebook later, upload a new version and re-run; otherwise leave these two public resources online through judging.
5. **Upload the video to YouTube** (public or unlisted, not private) from `submission/demo_video.mp4`. Use the title/description/chapters in `submission/youtube_metadata.md`, add `[PUBLIC_DEMO_URL]`, and paste the video URL into `[YOUTUBE_URL]`.
6. **Create the Kaggle Writeup** inside PetFinder.my — AI Fur Good.
   - Title: as in `submission/writeup.md`; paste the body (≤1,500 words).
   - Attach the public notebook under **Project Files**.
   - Media Gallery: upload `submission/cover.png`, the seven screenshots in `submission/screenshots/`, and add the YouTube link.
   - Add the live project link and the GitHub link in the relevant link fields.
   - If the Writeup form has extra short-answer fields, use `submission/writeup_form_fields.md` (prepared alongside this checklist).
   - Preview, ensure the 1,500-word indicator is within limit, and **Submit** (saving a draft alone is not enough).
7. **Final link check** (log out/incognito):
   - [ ] Demo URL opens and `/healthz` is healthy; keep it online through judging (winners expected 30 April 2027).
   - [x] Notebook runs end-to-end in Kaggle and is public (already published; see above).
   - [ ] YouTube link plays without sign-in.
   - [x] GitHub repo is public and contains no raw data, secrets or credentials (already published).
   - [ ] `python scripts/check_submission.py` passes after placeholders are replaced (placeholders remain only if you intend to paste links in Kaggle UI; replace them in the markdown text too for a clean record).
8. **Submit as soon as the above is true**; edits/replacements remain possible until the deadline. Do not include judge-only credentials — the demo is public and uses no secrets.

## Optional polish (only if time permits)

- Add a short “Updates” section to the Writeup after deployment with the real URL and any live pilot learnings.
- Re-run `python scripts/run_all.py` after any model/data change; then re-capture screenshots/video.
- Record a one-line note of any judge feedback without changing the public demo's simulation disclaimers.

## Do not do

- Do not upload `data/raw/` or full starter-dataset archives/photos to GitHub or the demo.
- Do not scrape or query the live PetFinder.my website/app; the demo uses only a small attributed historical subset.
- Do not add real payment credentials, API keys, emails, or real donor information to the app or notebook.
- Do not present the synthetic GiveWise result as real-world uplift, or the historical demo profiles as current listings.
