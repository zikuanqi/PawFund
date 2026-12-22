# Deploying the PawFund demo

The repository ships with trained model artefacts and a small set of historical
starter-data demo profiles, so the live app does **not** need to download data or
touch any external API at request time. Payment flows are intentionally
simulated and labelled as such.

## 0. Local check (2 minutes)

```powershell
cd D:\kaggle\petfinder-ai-fur-good
python -m pip install -r requirements-dev.txt
python app\app.py
# open http://127.0.0.1:5000/healthz  → {"ok": true, ...}
# open http://127.0.0.1:5000/
```

The first request loads MobileNetV3-Large and the three ML artefacts. If
`models/mobilenet_v3_large_embedder.pt` is present (it is in this package), no
network download is needed.

## 1. Hugging Face Spaces (free CPU, quickest path)

1. Create a new **Docker** Space (public) owned by your account.
2. Push this repository as the Space repo (or upload files through the web UI).
   The root `Dockerfile` listens on port **7860** and exposes `/healthz`.
3. Wait for the build; open `https://<user>-<space>.hf.space/healthz` and confirm
   `"ok": true`.
4. Keep the Space running through judging. The default Space filesystem is
   ephemeral — fine for the demo; add persistent storage or switch hosts if you
   want ledger survival across restarts.

No secret is required for a demo. Optionally set `PAWFUND_SECRET_KEY` as a Space
secret. Never put real payment credentials in this hackathon build.

## 2. Render (managed Docker + persistent disk)

`render.yaml` is included. From the Render dashboard choose **New → Blueprint**
and point at your public GitHub repository. The Starter plan gives a small
always-on instance in Singapore (change the region in the dashboard if needed).
The disk mount `/data` persists SQLite and uploads. Set `PAWFUND_SECRET_KEY` as
a secret (Render can generate one). Health check path: `/healthz`.

## 3. Fly.io

```powershell
fly launch --copy-config --no-deploy -a <your-unique-app-name>
fly volumes create pawfund_data -r sin -s 1
fly secrets set PAWFUND_SECRET_KEY=<random-long-string>
fly deploy
```

`fly.toml` is pre-wired for one 1 GB shared-CPU machine, `/data` mount and the
`/healthz` check. Confirm with `curl https://<app>.fly.dev/healthz`.

## 4. After deploy: link the submission

The writeup contains clearly marked placeholders. Replace them once, then upload
the public assets:

| Placeholder | Where to get the real link |
| --- | --- |
| `[PUBLIC_DEMO_URL]` | URL of the deployed Space / Render / Fly service |
| GitHub repository | Already published: https://github.com/zikuanqi/PawFund (models included, raw data excluded) |
| Notebook link | Already published: https://www.kaggle.com/code/zikuanqi/pawfund-validation-notebook (run completed, `Notebook check passed`); companion dataset https://www.kaggle.com/datasets/zikuanqi/pawfund-processed |
| `[YOUTUBE_URL]` | Public or unlisted YouTube upload of `submission/demo_video.mp4` |

Suggested writeup word budget: 1,500 max (ours is about 1,400 — verify after any
edits with `python scripts/check_submission.py`).

## 5. Smoke tests for the live URL

```powershell
$base = "https://your-demo.example"
Invoke-RestMethod "$base/healthz" | ConvertTo-Json -Depth 5
(Invoke-WebRequest "$base/").StatusCode           # 200
(Invoke-WebRequest "$base/radar").StatusCode      # 200
(Invoke-WebRequest "$base/allocator").StatusCode  # 200
(Invoke-WebRequest "$base/about").StatusCode      # 200
```

Then open the site in a private window and run the full path: make a Pawtrait →
simulate a gift → confirm receipt → join a Pack → unlock Pawtrait Plus →
download the 4K card. Do not submit a real payment form; this build has none.

## 6. Operational notes

- **State:** `PAWFUND_DB` (SQLite) and `PAWFUND_UPLOADS`. Mount both on a
  persistent disk if you need them to survive redeploys.
- **Reset demo:** stop the app, delete the DB file and uploads, start again.
- **Uploads:** EXIF is stripped, max 8 MB, JPEG/PNG/WebP, 9000 px source limit,
  deduplicated per user by SHA-256. Add a cron cleanup of old uploads outside the
  demo scope.
- **Rate limits:** in-process by default. For multiple workers put limits in
  Redis or at the reverse-proxy/CDN layer. The demo runs one Waitress process.
- **Secrets:** set `PAWFUND_SECRET_KEY` in production. Demo payment endpoints
  are intentionally simulated; integrating a real gateway requires a separate
  security review (webhooks, idempotency, PCI scope, refunds, receipts).
- **Scaling:** if traffic grows, put the read-mostly model service behind a
  small worker pool and leave Pawtrait export in the browser. Do not add an LLM
  to the request path — it would break the low-cost design.
