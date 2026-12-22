# Data card

## 1. Historical PetFinder.my Adoption Prediction (starter data)

- **Source:** PetFinder.my / Kaggle, *PetFinder.my Adoption Prediction* (2019).
  Included in the AI Fur Good starter archive at
  `petfinder-adoption-prediction/`.
- **Size used:** 14,993 labelled training profiles with 58,311 photos, 14,442
  sentiment JSON documents (551 missing) and metadata JSON. The original test
  split (3,972 profiles) is not used for supervised development because it has
  no labels.
- **Target:** `AdoptionSpeed`, ordinal 0–4 (same week, 1 month, 2–3 months,
  3–6 months, 6+ months/no adoption). Distribution: 2.7%, 20.6%, 26.9%, 21.7%,
  28.0%.
- **Inputs used:** pet attributes (species, age, gender, breeds, colours, size,
  fur, vaccination, deworming, sterilised, health, quantity, fee, state, photo
  and video counts), free-text profile description, Google Cloud sentiment
  summary, first photo embedding and low-level photo statistics. Name text and
  rescuer ID itself are not direct model features (rescuer frequency only).
- **Demo subset:** 12 profiles are copied to `app/static/demo/pets/` with
  attribution. They are historical data, **not live listings**. No raw csv or
  photo archive is included in the public repo package.
- **Limits:** observational, 2019 Malaysia, labels are coarse and potentially
  stale. Photo/text associations are not causal. Rescuer behaviour can encode
  leakage-like patterns; we avoid target encoding on high-cardinality rescuer.

## 2. Historical PetFinder.my Pawpularity Contest (starter data)

- **Source:** PetFinder.my / Kaggle, *Pawpularity Contest* (2022), included at
  `petfinder-pawpularity-score/`.
- **Size used:** 9,912 labelled training photos with 12 binary composition flags
  and a 1–100 Pawpularity target derived from page-view statistics.
- **Inputs used:** frozen ImageNet MobileNetV3-Large embedding (1280-d, PCA 128)
  and 11 deterministic image statistics. The live app model does **not** use the
  12 manually supplied flags, because a fresh upload does not have them.
- **Flags-aware variant:** used only for ablation / photo-tip understanding.
- **Limits:** appeal is a noisy page-view proxy, not welfare or adoption. It
  over-represents the sort of photos PetFinder.my volunteers chose to list.

## 3. Synthetic donor sessions (documented, not real donors)

- **Generator:** `src/pawfund/synthetic.py`, seed 2027, 200,000 sessions.
- **Fields:** donor segment, channel, photo appeal, wait-risk, affinity, sponsor
  match active, daily streak, prior gifts/amount, device class, weekend and a
  uniformly randomised ask among RM10/20/30/50.
- **DGP:** conversion is a logistic function of context and price sensitivity;
  conditional gift is log-normal around the ask. Target RM25 conversion ≈ 6%.
  The full coefficients and target are in the module and written to
  `models/giving_spec.json` / `reports/giving_metrics.json`.
- **Use:** GiveWise design + decision benchmark. **Never** presented as evidence
  of real donor behaviour. Replace with logged, randomised pilot data before
  changing asks in production.

## 4. Pretrained model & fonts

- MobileNetV3-Large ImageNet weights from `torchvision` (BSD-style licence).
  The local state dict (`models/mobilenet_v3_large_embedder.pt`) is derived
  from these weights and used as a frozen feature extractor.
- Fraunces and DM Sans webfonts via Google Fonts (SIL Open Font License),
  self-hosted in `app/static/fonts/`.
- No generative image model, no LLM, no live PetFinder.my endpoint, no scraped
  listing photos were used.

## 5. Licensing of project outputs

- Code: MIT (see `LICENSE`).
- Written docs, cards, original figures: CC BY 4.0.
- Starter datasets remain subject to PetFinder.my/Kaggle competition terms and
  are **not** relicensed by this project. They were used only for the
  hackathon/demo. Model weights learned from starter data are shared for the
  hackathon; they contain no raw rows, IDs, text or photos.
- Demo images: limited subset, credited in
  `app/static/demo/pets/CREDITS.md`.

## 6. Privacy

No account, email address, analytics pixel, ad script or real payment data is
collected. A first-party session cookie holds an opaque UUID, CSRF nonce and
referral/visit state. Uploads are decoded, resized, EXIF stripped and stored
locally under the demo upload directory; anyone can avoid uploading personal
photos and use the starter demo profiles instead. The app sets `noindex` while
in demo mode. Production would need a retention/deletion policy and a DPIA.
