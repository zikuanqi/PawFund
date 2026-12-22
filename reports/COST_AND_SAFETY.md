# Cost, margin & safety notes

All costs below are editable planning assumptions, not forecasts. See `reports/unit_economics.csv` and `scripts/cost_model.py`.

| scenario | active_users_month | hosting_rm_month | inference_rm_per_1000_users | storage_etc_rm_month | total_cost_rm_month | gift_conversion_pct | avg_gift_rm | premium_attach_pct | premium_price_rm | gift_funds_rm | premium_funds_rm | expected_funds_rm | cost_as_pct_of_funds | break_even_active_users |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| low | 1000 | 32 | 0.1 | 0.5 | 32.6 | 1.0 | 20.0 | 0.4 | 12 | 200.0 | 48.0 | 248.0 | 13.15 | 131.5 |
| base | 1000 | 25 | 0.06 | 0.3 | 25.36 | 4.0 | 31.2 | 1.5 | 12 | 1248.0 | 180.0 | 1428.0 | 1.78 | 17.8 |
| high | 1000 | 28 | 0.08 | 0.4 | 28.48 | 6.0 | 38.0 | 3.0 | 12 | 2280.0 | 360.0 | 2640.0 | 1.08 | 10.8 |

**Interpretation:** at 1,000 active users/month in the base case (4.0% gift conversion, RM31.20 average gift, 1.5% Pawtrait Plus attach at RM12), PawFund handles RM1,428 in simulated funds against about RM25.36 of hosting/inference/storage (1.78%). The break-even audience size is ~18 active users in the base case and ~132 in the conservative case. At 10,000 active users a larger RM60.90 host still costs 0.43% of RM14,280 modelled funds.

No paid LLM, image-generation or external inference API is in the request path. Pawtrait cards (including the 4K export) are drawn in the visitor’s browser. The app runs in one small Waitress process with SQLite. Hosting estimates (RM22–32/month) are for a small shared-CPU always-on instance; actual quotes depend on host and region.

## Safety checklist

- [x] No real payment credentials or charges; all checkout/sponsor actions labelled simulated.
- [x] Server-side allowlist (RM10/20/30/50); fixed server-side Plus price; per-session demo cap RM500.
- [x] Idempotency token for gifts; duplicate premium purchase returns existing receipt; sponsor match capped by pool and per-gift cap.
- [x] CSRF token on POST; strict CSP; X-Frame-Options DENY; nosniff; no outbound scripts.
- [x] Rate limits: upload 8/10 min; payment 18/min; generic API limits; 4th share/day earns zero Paws.
- [x] Honeypot field + minimum dwell time for uploads/payments.
- [x] Upload: 8 MB cap, PIL verify/re-encode, JPEG/PNG/WebP only, 160 px min, 9000 px source max, EXIF stripped, SHA-256 dedupe, random renamed storage, no public listing.
- [x] Paws server-side, daily caps, no cash value, pack switching re-links unassigned events without double-counting.
- [x] No live PetFinder.my scraping; demo photos are small attributed historical subset.

## Items deliberately left for production

- Real payment gateway integration (PCI/webhooks/refunds/receipts), KYC/verification of shelters/rescuers, payout approval and reconciliation.
- Persistent multi-worker session/rate-limit store, alerting, backups, retention/export/deletion policy, DPIA.
- Live randomised ask experiment with a pre-registered primary metric and guardrails (donor complaints, refunds, long-term retention).
- Legal review of premium/donation framing and tax treatment in Malaysia.

