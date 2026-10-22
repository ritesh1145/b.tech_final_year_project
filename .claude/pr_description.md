# Phase 7.1: dashboard (live alerts, history, review queue, graph view, trends & models)

Turns the single Analyze page into a 6-page dashboard. Details, endpoints and screenshots: `docs/dashboard.md`.

## Backend
- `GET /api/history`: new filters `category` (C1-C9), `date_from` / `date_to`, `mode`; `level` also accepts `Medium,High`. Old params unchanged. Rows whose SMS expired are rebuilt from `predictions` + `explanations` (`sms_deleted: true`).
- `WS /ws/alerts`: pushes every Medium / High / Critical check. `ConnectionManager` + loop captured in lifespan + `run_coroutine_threadsafe` from `_store()`; all errors are swallowed, so analyze never fails because of a socket.
- `GET /api/trends?days=30`: per-day counts by risk level, fraud type and feedback label (MongoDB aggregate); `[]` when empty.
- `GET /api/models`: metrics read from `docs/results_*.csv/md` (new `services/results_service.py`) + stored predictions per `model_version`. No models are loaded or retrained.
- `GET /api/graph/{vpa}`: nodes get `suspicious` (reported / confirmed-fraud payee); `?optional=true` returns `null` instead of 404.
- `schemas.py`: only a new `AlertMessage` model; no existing field changed. `requirements.txt`: + `websockets` (uvicorn needs it for WebSockets).

## Frontend
- `react-router-dom` + `recharts`; top nav; Analyze UI moved unchanged to `pages/Analyze.jsx`.
- New pages: `Alerts`, `History`, `Review`, `Graph`, `Trends` (lazy-loaded, so recharts is not in the main bundle). Shared `CaseModal` (RiskCard in a modal) and `constants.js` (band / C-type colours and names).
- All new calls in `services/api.js`.
- `GraphView`: payee nodes are now orange; reported / confirmed-fraud payees are red with a legend entry.

## Testing checklist
- [ ] `/api/health` shows storage backend "mongodb": **not tested** (Docker not installed on my machine). Everything below ran with the in-memory fallback (`storage.backend = "memory"`).
- [x] Analyze 3 example SMS + replayed transactions: all appear in History (3 SMS + 24 replays + 5 extra SMS = 32 rows).
- [x] Live alerts: a High SMS arrived over the socket **21 ms** after the request; Low SMS did not appear (3 s timeout). Status shows "reconnecting… polling every 5 s" with the backend stopped, and "connected (live)" again after restart without reloading.
- [x] Review queue: labelled one case Fraud (C1) and one Not fraud: both left the queue (2 left → 0 left), labels show in History, `quickrefund42@paytm` reputation 1.00 → 0.65 (`confirmed_fraud: 1`, `category_counts: {C1: 1}`), feedback stored with `source=analyst`, `confidence=confirmed`.
- [x] History filters: level=High → 14; + category=C6 → 3; + today's date range + unlabelled → 3; date range tomorrow → 0 ("No checks match these filters"). Bad date → 422.
- [x] Trends: charts show the counts above (32 checks, 18 Medium+High, 1 fraud / 1 not-fraud label); empty DB shows "No checks yet", `/api/trends` returns `[]`, no errors.
- [x] Memory mode: every page loads and works (MongoDB was not running, so the backend started in memory mode).
- [x] `npm run build` passes; browser console has no errors on any page.
- [x] Robustness: 5 WebSocket clients aborted without a close handshake, then 3 analyze calls → all 200, no exceptions in the server log.
- [x] Analyze page regression: example SMS → risk card, EN/हिंदी advice toggle and "Yes, this was fraud" feedback all work.

Screenshots: `docs/images/dashboard_{alerts,history,review,graph,trends,models}.png`
