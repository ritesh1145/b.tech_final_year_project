# Dashboard (Phase 7.1)

The single Analyze page is now a small dashboard with six analysis pages, plus Sign in, My account and Users (11 Dec 2026) (React Router, plain CSS in `App.css`,
charts with Recharts). All backend calls are in `frontend/src/services/api.js`.

## Run
```
Get-Service MongoDB                        # MongoDB service running (without it the API uses an in-memory DB)
$env:HASH_SALT="<any long secret>"         # PowerShell
cd backend;  uvicorn main:app --reload     # http://127.0.0.1:8000/docs
cd frontend; npm install; npm run dev      # http://localhost:5173 (development)
cd frontend; npm run build                 # then the backend serves it at http://localhost:8000 (also for phones)
```
`services/api.js` picks the API address from the page: on port 5173 the backend on the same machine at :8000,
otherwise the page's own address (`VITE_API_BASE` overrides it).

## Sign-in and roles (11 Dec 2026)
The dashboard opens on **Sign in / Create account** (`pages/Login.jsx`). After sign-in the token is kept in
`localStorage` (`payshield_token`) and sent as `Authorization: Bearer` with every call; a 401 clears it and returns
to the sign-in page. `src/auth.jsx` holds the signed-in account for all pages. The live alerts WebSocket sends the
token as `?token=` (browsers cannot set headers on a WebSocket). The Android app opens the dashboard as
`<server>/#token=...`; the page stores the token and removes it from the address bar.

| Role | Pages in the menu |
|---|---|
| user | Analyze (SMS + pre-payment check as their own UPI user id), History (own checks), My account |
| analyst | all of the above for every check, plus Live alerts, Review queue, Graph view, Trends & models, transaction replays |
| admin | everything, plus **Users** |

New pages: **My account** (`/account`: name, UPI user id, device id, change password, sign out, delete account and
data) and **Users** (`/users`, admin: all accounts with role, UPI user id, joined, last sign-in; change role,
disable or enable; your own row is locked). The first account on a new database becomes admin.

Style: muted navy theme (`--brand #34507f`), PayShield shield logo, step cards on Analyze, risk meter on the risk
card, and a phone layout below 640 px (the menu scrolls sideways).
`pip install -r backend/requirements.txt` now also installs `websockets`, which uvicorn needs for `/ws/alerts`.

## Pages
| Page | Route | What it does |
|---|---|---|
| Analyze | `/` | Paste an SMS, replay a test transaction (analysts and admins) or check a payment before paying; risk card with advice (EN/HI) and feedback buttons. |
| Live alerts | `/alerts` | Every Medium / High / Critical check appears at the top within ~1 s (WebSocket). Colour = severity (Low `#2e9e5b`, Medium `#e0a100`, High `#d63a2f`, Critical `#8e1b14`). Shows "connected" or "reconnecting"; reconnects every 3 s and polls `/api/history` every 5 s while the socket is down. Click an alert for the full risk card. |
| History | `/history` | Table of stored checks: time, SMS preview, risk, score, fraud type, mode, payee, user action, feedback label. Filters in one row: risk level, fraud type (C1-C9), date range (local days), mode, unlabelled only. Click a row for the risk card, click a payee for its graph. Rows whose SMS expired (7-day TTL) show "SMS deleted after 7 days" and are rebuilt from `predictions` + `explanations`. |
| Review queue | `/review` | Unlabelled Medium checks (tick "Include High risk" for High too). Each case shows the SMS, score, top 3 SHAP reasons and predicted type. "Fraud" (with a C1-C9 dropdown pre-set to the predicted type) or "Not fraud" posts `/api/feedback` with `source="analyst"`, `confidence="confirmed"`; labelled cases leave the queue. A fraud label lowers the payee's reputation. |
| Graph view | `/graph?vpa=` | Enter a payee UPI id (or click one in History). Shows the evidence graph (existing `GraphView`) and the payee's reputation, reports, confirmed-fraud count and confirmed types. Payees that users reported or confirmed as fraud are drawn **red** (normal payees are now orange). If the payee is not in the transaction data, only its reputation is shown. |
| Trends & models | `/trends` | Tiles (checks, Medium+High, labels), line chart of checks per day by risk level, stacked bars of fraud types per day, feedback table, and a models table (PR-AUC, F1, recall, precision with ± std) plus the categoriser results and stored predictions per `model_version`. Shows "No checks yet" when the DB is empty. |

Chart rules followed: one y-axis per chart, legend and tooltip on every chart, a colour always means the
same series (bands use the colours above everywhere; each fraud type C1-C9 has one fixed colour in
`frontend/src/constants.js`).

## New and changed endpoints
| Method | Path | Notes |
|---|---|---|
| GET | `/api/history?limit=&level=&unlabelled=&category=&date_from=&date_to=&mode=` | New filters. `level` can be one band or a comma list (`Medium,High`); `category` = C1-C9 (`category.primary`); `date_from` / `date_to` = ISO date or datetime in UTC (a plain `date_to` date includes that whole day); `mode` = `text_only` / `full_context`. `limit` is capped at 500. Old calls work unchanged. |
| WS | `/ws/alerts` | Pushes `{pred_id, created_at, risk_band, severity, risk_score, mode, category, category_name, sms_preview (80 chars), payee_vpa}` (`AlertMessage` in `schemas.py`) for every Medium / High / Critical check. |
| GET | `/api/trends?days=30` | `[{date, total, by_level:{Low,Medium,High}, by_category:{C1..}, feedback:{fraud,not_fraud}}]`, one row per UTC day that has data; `[]` when empty. MongoDB aggregation on `predictions` and `feedback`. |
| GET | `/api/models` | `{risk_models, categorizer, predictions_per_version}` read from `docs/results_models.csv`, `results_ablation.csv`, `results_gnn.md`, `results_categorizer.md` (`backend/services/results_service.py`). Nothing is retrained or loaded. |
| GET | `/api/graph/{vpa}?optional=true` | Nodes now carry `suspicious` (payee reported or confirmed as fraud). With `optional=true` an unknown VPA returns `null` instead of 404 (the graph page uses this so the browser console stays clean). |

## How the live alerts work
The analyze endpoints are sync (FastAPI runs them in a worker thread), so `_store()` cannot `await`.
A `ConnectionManager` in `main.py` keeps the open sockets and the event loop captured at startup
(lifespan); `_store()` calls `asyncio.run_coroutine_threadsafe(manager.broadcast(msg), loop)`. Building or
sending an alert is wrapped in `try/except`, and a socket that fails is dropped, so a broken client can never
fail an analyze request (tested by aborting five sockets mid-stream: analyze still returned 200).

## Privacy
The dashboard pages added no collections; accounts added `users`, `sessions` and `login_attempts` (`docs/storage.md`). The alert message includes the payee VPA only in the live push (as the risk card
already does); nothing new is stored, and the stored data stays hashed (`storage.hash_id`).

## Screenshots
| | |
|---|---|
| ![Live alerts](images/dashboard_alerts.png) | ![History](images/dashboard_history.png) |
| ![Review queue](images/dashboard_review.png) | ![Graph view](images/dashboard_graph.png) |
| ![Trends](images/dashboard_trends.png) | ![Models](images/dashboard_models.png) |
