# Explainable Temporal-Graph-Based UPI Fraud Detection with Real-Time Pre-Payment Risk Advisory

B.Tech final-year project - Ritesh Singh, Aditi Yadav, Pareekshit Singh. Guide: Dr. Swati Singal; co-guide: Dr. Shelja Sharma
(Sharda University).

Most UPI fraud tricks the user into approving the payment themselves: a fake collect request, a phishing SMS, a
caller pretending to be the bank. This system checks a payment **before the user enters the PIN** and:

- scores the risk from the payment, the user's own history and the network of accounts around the payee;
- explains the score in plain words (SHAP) and shows the suspicious accounts around the payee (graph evidence);
- names the fraud type (C1-C9, e.g. collect-request scam, account takeover, mule network);
- gives advice for that type and stage (before / after payment) in English and Hindi;
- stores every check and the user's feedback in MongoDB for review and retraining;
- works like a real website and app: sign-in accounts with roles (user / analyst / admin), the dashboard served by
  the backend, and an Android app that checks payments and opens the same dashboard;
- checks a pasted or received SMS with a message-level scam model (SMS checker v2) that leaves genuine bank alerts
  and OTP messages Low.

It only advises. It never touches money, PINs or bank systems. The data is synthetic, so the scores describe a
prototype, not a production system.

![Risk card for a replayed transaction](docs/images/demo_full_context.png)

**Everything about the project in one file** (idea, datasets, features, models, every experiment and number, how to
run and demo, timeline, known issues, viva questions): [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md).

**Research paper (6 pages, IEEE two-column):** [`docs/paper/paper_final_ieee.pdf`](docs/paper/paper_final_ieee.pdf).

**Full project status, results and next steps:** [`docs/project_status.md`](docs/project_status.md).

---

## Key results (test period, mean of 5 seeds 42-46, tuned XGBoost)

**Model comparison** (what the paper compares; each model trained and evaluated offline):

| Model | Dataset v2 PR-AUC | Dataset v3 PR-AUC | Source |
|---|---|---|---|
| XGBoost, SMS features only (A) | 0.928 | 0.636 | `docs/results.md`, `docs/v3/results.md` |
| + user history (A+B) | 0.975 | 0.702 | same |
| + graph features (A+B+C, full model) | 0.993 | 0.753 | same |
| + GraphSAGE fusion | 0.993 (w = 1.00) | **0.763** | `results_fusion.md` |
| **Pre-payment check (no SMS needed), calibrated XGBoost** | **0.973** | **0.713** | `results_precheck.md` |

**Live system** (what `POST /api/precheck` runs: the precheck XGBoost fused with the live GraphSAGE score, then
calibrated; `results_live_graph.md`): PR-AUC **0.971** (v2) / **0.722** (v3), mean of 5 seeds. In that file the
same XGBoost without GraphSAGE scores 0.970 / 0.709; it differs from 0.973 / 0.713 above only because the
calibration is fitted in float64 there and in float32 in `train_precheck_model.py`. The deployed v3 model (seed 42)
goes from 0.706 to 0.722 with the fusion; on v2 validation picks w = 1.0, so the fusion changes nothing.

- History and the account graph each add to the SMS features; on v3 the learned GraphSAGE embedding adds +0.010
  on top (on v2 it adds nothing).
- Checking **before** paying costs little: precheck vs full model on the same payments 0.973 vs 0.992 (v2) and
  0.713 vs 0.738 (v3) (`results_precheck.md`, seed 42).
- Speed (v3, 11 Dec 2026, `docs/results_latency.md`): one pre-payment check p95 **9.4 ms** as measured by the API
  (15.1 ms summed over all stages incl. storage); target < 200 ms. Load (`docs/results_load.md`): 4 workers, 100
  phone users p95 **71 ms** with the in-memory stores and **43 ms with real MongoDB and Redis** (Docker), 0 errors,
  no check over the app's 1.5 s fail-open limit.
- Live features match the offline training features exactly (0 mismatches over 210,000 / 450,000 values, v2 / v3).
- v3 (30k txns, 180 days, 2% label noise, all 9 fraud types) is deliberately harder than v2 (15k txns, 90 days).
- SMS parser on a blind set of 30 new formats (11 Dec 2026): amount, payee VPA and link 1.00, all five fields 0.50;
  AutoPay mandates, refunds and new urgency wording are the weak spots (`docs/results_parser.md`, section 1c).
- Limitation found: the first SMS-only model did not carry over to SMS from another generator (seed_2500 set, v3
  PR-AUC 0.654, 75.4% of legitimate SMS flagged; `docs/v3/results_seed2500.md`), and real bank SMS such as OTPs and
  large credits were flagged. **Fixed for the app (11 Dec 2026) by the SMS checker v2**, which judges whether the
  message itself is a scam: safe SMS flagged on seed_2500 66.6% -> 2.9%, on unseen message templates 79.1% -> 6.3%,
  scams caught 98.8% / 91.2% (message labels, 5 seeds, `docs/results_sms_v2.md`). Still tested on generated SMS only.

---

## How to run (Windows)

You need **Python 3.12**, **Node.js 18+** and **MongoDB** (optional but recommended: without it nothing is kept
after the backend stops). Run every command from the project folder unless it says otherwise.

### 1. One-time setup
```powershell
py -3.12 -m venv venv312
venv312\Scripts\python.exe -m pip install -r requirements.txt -r backend/requirements.txt httpx
cd frontend
npm install
npm run build
cd ..
```
MongoDB Community as a Windows service (once; accept the administrator prompt; it then starts with Windows):
```powershell
winget install --id MongoDB.Server -e
```
Optional, for GraphSAGE edge importance in the graph view (large download):
```powershell
venv312\Scripts\python.exe -m pip install torch torch_geometric
```

### 2. Start the backend (terminal 1)
```powershell
cd backend
..\venv312\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```
Wait for `Application startup complete`. The API loads the transaction history into the live feature store in
the background (about 10 s); until then `/api/precheck` answers 503.

### 3. Start the frontend (terminal 2)
```powershell
cd frontend
npm run dev
```

### 4. Open and sign in
| URL | What |
|---|---|
| http://localhost:5173 | dashboard (development server, reloads on every change) |
| http://localhost:8000 | the same dashboard served by the backend (the last `npm run build`; also used by phones and the app) |
| http://127.0.0.1:8000/docs | interactive API docs (try every endpoint) |
| http://127.0.0.1:8000/api/health | status of models, storage, feature store, graph importance |

Stop with `Ctrl+C` in each terminal.

On the first visit, **Create an account**. The first account on a new database becomes **admin**.

### Accounts and database
- **Database:** MongoDB Community 9.0 runs on the laptop as a Windows service (installed with
  `winget install MongoDB.Server`; it starts with Windows). The backend uses it automatically
  (`/api/health` -> `storage.backend` = `mongodb`); without it, data is kept in memory and lost on restart.
- **Accounts:** sign in on the dashboard or in the app. The **first account created becomes admin**; later ones are
  users. An admin gives the analyst role on the **Users** page.

| Role | Can |
|---|---|
| user | check payments and SMS, see and label only their own checks, report payees, manage their account |
| analyst | also every check: live alerts, review queue, graph view, trends, replays |
| admin | also manage accounts (role, disable) |

- Passwords are stored only as Argon2id hashes; sign-in tokens only as SHA-256 hashes, valid 30 days
  (`SESSION_DAYS`), ended at sign-out, password change (other devices) or when an admin disables the account.
  5 wrong passwords lock the email for 15 minutes. "Delete my account and data" removes the account and every check.
- Set your **UPI user id** (demo users U0001-U1000) under *My account*: pre-payment checks use its history.
- **See the data:** MongoDB Compass (`winget install --id MongoDB.Compass.Community -e`) -> connect to
  `mongodb://localhost:27017` -> database `upi_fraud` (it appears after the first saved check or account).
- The offline experiment scripts switch sign-in off for their own runs (`AUTH=off`); never use `AUTH=off` for a demo
  that others can reach.
- Tested on 11 Dec 2026: 20 access rules in an API test (own checks only, analyst pages refused to users, lockout,
  old token refused after sign-out, delete removes every record) and a browser run against the real MongoDB.

### If something does not start
| Symptom | Fix |
|---|---|
| `No module named uvicorn` | run Python from the project: `..\venv312\Scripts\python.exe -m uvicorn ...` (plain `python` may be another version) |
| `/api/health` shows `storage: memory` | MongoDB was not running when the backend started: check `Get-Service MongoDB`, then restart the backend |
| phone cannot connect | start the backend with `--host 0.0.0.0`, allow it in Windows Firewall, same Wi-Fi, use the laptop's IP from `ipconfig` |
| page looks old on port 8000 | run `npm run build` in `frontend/` again |

Online hosting without the laptop was tried and not used (free plans too small for the graph model);
details in `PROJECT_GUIDE.md`, section 25.

### On a phone (Android app + dashboard)
The phone app sends every check to the backend on the laptop, so the laptop must be running and the phone must be
able to reach it over Wi-Fi.

**A. Start the backend so the phone can reach it** (on the laptop)
1. Build the dashboard once: `npm run build` in `frontend/`.
2. Start the backend listening on the network (not only on the laptop itself):
   ```powershell
   cd backend
   ..\venv312\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
   ```
   If Windows asks whether Python may use the network, click **Allow** (tick Private networks).
   Without `--host 0.0.0.0` the backend listens on `127.0.0.1` and only the laptop can reach it.
3. Find the laptop's address: run `ipconfig` and note the **IPv4 Address** under *Wireless LAN adapter Wi-Fi*
   (for example `10.5.48.251`). It can change when the laptop reconnects to Wi-Fi.

**B. Check that the phone can reach the laptop**
Connect the phone to the same Wi-Fi and open `http://<laptop-ip>:8000/api/health` in the phone's browser.
- Text appears: the connection works.
- It times out: the Wi-Fi blocks devices from talking to each other (common on college and public Wi-Fi). Turn on
  the phone's **mobile hotspot**, connect the laptop to it, run `ipconfig` again and use the new address.

**C. Build the APK** (once, and again after any change in `android/`)
```powershell
cd android
$env:JAVA_HOME = (Get-ChildItem .jdk -Directory)[0].FullName
.\gradlew.bat assembleDebug
```
Gradle needs Java 17. `android/.jdk` is not in git: on another laptop install a JDK 17
(`winget install --id Microsoft.OpenJDK.17 -e`) and set `JAVA_HOME` to it, or open `android/` in Android Studio
and press Run. The APK is `android/app/build/outputs/apk/debug/app-debug.apk` (about 8 MB).

**D. Install and sign in** (on the phone)
1. Copy the APK to the phone (USB, Google Drive or WhatsApp to yourself) and open it. Allow *Install unknown apps*
   for the app you opened it from when Android asks.
2. On the sign-in screen, set the server to `http://<laptop-ip>:8000`. **Do not keep `http://10.0.2.2:8000`**: that
   address works only on the Android emulator. Then sign in, or tap *Create an account*.
3. Allow **SMS** and **notifications** when asked, and grant **notification access** (Settings → Apps → Special
   access → Notification access → PayShield) if you want background checks of collect requests.
4. In the app's Settings, set your UPI user id (demo users `U0001`-`U1000`, for example `U0465`) and the UPI app
   you pay with.

**E. Use it**
- **Scan QR code** or open a `upi://pay` link: the risk card appears before the UPI app opens. Choose *Don't pay*,
  *Continue to pay* (*Pay anyway* when the risk is Medium or High) or *Report this payee*. A cancelled payment is
  not added to your history; a paid one is. Demo QR codes: `docs/images/demo_qr_mule.png`, `demo_qr_fraud.png` (High),
  `demo_qr_safe.png` (Low); scan them from the laptop screen.
- Incoming bank SMS and collect-request notifications are checked in the background; Medium or High gives a warning.
- **Open dashboard** shows the full web dashboard inside the app, already signed in.
- If the laptop is off or unreachable, the app waits at most 1.5 s, says "Couldn't verify this payment" and lets
  the user continue (it never blocks a payment).

| Problem on the phone | Fix |
|---|---|
| `failed to connect to /10.0.2.2` | the emulator address is still set: change the server to `http://<laptop-ip>:8000` |
| `failed to connect to /<laptop-ip>` after 8000 ms | backend not started with `--host 0.0.0.0`, firewall blocked, laptop IP changed, or the Wi-Fi blocks devices (use the phone's hotspot) |
| "Sign in again" | the token expired or the account was signed out elsewhere: sign in again |
| No SMS warnings | SMS permission not allowed: Settings → Apps → PayShield → Permissions |

### 5. Demo (Analyze page)
Sign in as an admin or analyst to see all three steps (a normal user sees steps 1 and 3 and checks as their own
UPI user id).
1. **Paste an SMS:** click *Example 1/2/3*, then *Analyze SMS* (SMS checker v2: is the message itself a scam).
2. **Replay a transaction:** pick one from the dropdown (full model + graph evidence).
3. **Check a payment before paying:** click *Refund collect request*, *Usual shop payment* or
   *Large payment to a stranger*, then *Check payment* (pre-payment model with live features).

Every check then shows up in *History*, Medium/High checks in *Live alerts* and the *Review queue*, and a payee's
network in *Graph view*.

### 6. Demo checklist (before the presentation)
1. Check that MongoDB runs: `Get-Service MongoDB` shows `Running`. (Docker alternative: `docker compose up -d`
   for MongoDB and Redis; stop the MongoDB service first, both use port 27017.)
2. Start the backend with 4 workers, as measured in the load test:
   `..\venv312\Scripts\python.exe -m uvicorn main:app --port 8000 --workers 4` (from `backend/`). With a real Redis,
   start it once with 1 worker until `/api/health` shows the feature store `ready`, then restart with 4 workers, so
   the history is loaded once and not by every worker at the same time.
   **Memory:** each worker loads its own models, graph and feature store. In the 11 Dec 2026 rehearsal on a laptop
   with 7.7 GB RAM, 4 workers took about 3.5 GB and nearly ran it out of memory; 1 worker used about 0.45 GB.
   On a laptop with 8 GB, close other programs or use `--workers 2`.
3. Open http://127.0.0.1:8000/api/health: `config` is `config_v3.yaml`, `feature_store` is `ready`, `graph_score`
   is available, `storage` shows `mongodb` and `auth` shows `enabled: true`.
4. Run `npm run build` in `frontend/` once, open http://localhost:8000, sign in with the admin account and open each
   page once: Analyze, Live alerts, History, Review queue, Graph view, Trends & models, Users, My account. The
   browser console should show no errors. To show roles, sign in on a second browser as a normal user.
5. What to show on the Analyze page: one example SMS (SMS check), one replayed transaction (full context with
   graph evidence; then open its payee in *Graph view*), and the three pre-payment examples. The large payment to
   a stranger should come back High with a fraud type, three reasons and advice; it then appears in Live alerts.
6. Android (optional): install `PayShield.apk`, sign in on the first screen with the server address set to the laptop (for a phone, start the
   backend with `--host 0.0.0.0` and enter the laptop's Wi-Fi IP; `docs/android_app.md`). Scan the demo QR codes
   from a screen: `docs/images/demo_qr_mule.png` and `demo_qr_fraud.png` (High), `demo_qr_safe.png` (Low).
   Then stop the backend once to show "Couldn't verify this payment".
7. Afterwards: stop the backend. The MongoDB service keeps the data (accounts, checks, feedback).

### Options (set in terminal 1 before starting the backend)
| Want | PowerShell |
|---|---|
| Use dataset v2 instead of v3 (v3 is the default) | `$env:UPI_CONFIG="config.yaml"` |
| Your own hashing secret for stored ids | `$env:HASH_SALT="any-long-secret"` |
| Faster start without the feature store (precheck off) | `$env:FEATURE_STORE_PRELOAD="0"` |
| No sign-in (experiments only) | `$env:AUTH="off"` |
| Sign-in lasts N days (default 30) | `$env:SESSION_DAYS="7"` |
| Turn off GraphSAGE edge importance | `$env:GRAPH_IMPORTANCE="0"` |
| Another MongoDB server or database name | `$env:MONGO_URL="mongodb://host:27017"`, `$env:MONGO_DB="name"` (default `upi_fraud`) |
| Real Redis too (needs Docker) | `docker compose up -d` |

Without MongoDB / Redis the API automatically uses in-memory versions: everything works, but stored checks and
accounts are lost when the backend stops.

---

## Rebuilding data, models and results

All scripts read `config.yaml` (v2). Prefix with `$env:UPI_CONFIG="config_v3.yaml";` for v3.
Run from the project folder with `venv312\Scripts\python.exe <script>`, in this order:

```
ml/generate_v2.py  (or ml/generate_v3.py)      dataset
ml/graph/graph_features.py                     graph features
ml/features/build_features.py                  all 36 features
ml/train_baselines.py                          Experiments A, B, imbalance -> docs/results.md
ml/train_text_model.py                         text-only model
ml/train_precheck_model.py                     pre-payment model
ml/categorize/train_categorizer.py             fraud-type classifier (Experiment I)
ml/evaluation/evaluate.py                      evaluation checks and figures
ml/explain_global.py                           global SHAP figures
ml/graph/train_graphsage.py                    GraphSAGE (needs torch)
ml/fusion.py                                   hybrid fusion (Experiments C, D)
```
Checks and experiments (`ml/evaluation/`, `ml/graph/`):

| Script | Checks | Report |
|---|---|---|
| `feature_parity.py --hash` | live Redis features = offline features | `docs/results_feature_parity.md` |
| `precheck_check.py` | every test payment through `/api/precheck` | `docs/results_precheck_check.md` |
| `evidence_parity.py` | indexed graph evidence = original | `docs/results_graph_speed.md` |
| `latency_test.py [--quick]` | Experiment G, p95 < 200 ms | `docs/results_latency.md` |
| `parser_eval.py` | SMS parser accuracy, incl. the blind set `sms_parser_blind2.csv` | `docs/results_parser.md` |
| `shap_stability.py` | SHAP explanation stability | `docs/results_shap_stability.md` |
| `ml/sms/generate_sms_corpus.py`, then `ml/sms/train_sms_model.py` (v3) | SMS checker v2 vs the old text model on 4 test sets | `docs/results_sms_v2.md` |
| `ml/graph/experiment_f.py` (v3) | edge importance vs true mule rings | `docs/v3/results_gnn.md` |

---

## Project structure
```
backend/        FastAPI API (main.py), services/ (models, precheck, feature store, parser, fraud types,
                graph, storage, auth = accounts and sign-in), playbooks/ (advice EN/HI); also serves frontend/dist
frontend/       React + Vite dashboard (sign-in, account and user pages in src/pages, sign-in state in src/auth.jsx)
android/        Kotlin app (sign-in screen, pre-payment checks, SMS and collect-request warnings, dashboard)
ml/             data generators, feature building, training, graph (GraphSAGE), categoriser, evaluation
ml/models/      trained models (v2); ml/models/v3/ for v3
data/           raw/ datasets, processed/ features, eval/ hand-labelled SMS
docs/           results and design docs (v2), docs/v3/ (v3), images/
config.yaml     dataset paths, time split, seeds (v2); config_v3.yaml for v3
```

## Documentation
| Topic | File |
|---|---|
| Project status, all results, known issues, next steps | [`docs/project_status.md`](docs/project_status.md) |
| Dataset fields | [`docs/data_dictionary.md`](docs/data_dictionary.md), [`docs/dataset_issues.md`](docs/dataset_issues.md) |
| v2 vs v3 results | [`docs/results_v3.md`](docs/results_v3.md) |
| Pre-payment check | [`docs/precheck.md`](docs/precheck.md) |
| Live feature store | [`docs/feature_store.md`](docs/feature_store.md) |
| Storage, accounts, sign-in, feedback, privacy | [`docs/storage.md`](docs/storage.md) |
| Dashboard | [`docs/dashboard.md`](docs/dashboard.md) |
| Graph schema | [`docs/graph_schema.md`](docs/graph_schema.md) |
| Android app and real-phone test | [`docs/android_app.md`](docs/android_app.md) |
| Latency and load tests | [`docs/results_latency.md`](docs/results_latency.md), [`docs/results_load.md`](docs/results_load.md) |
| SMS parser accuracy | [`docs/results_parser.md`](docs/results_parser.md) |
| SMS checker v2 (message-level scam detection, realistic SMS corpus) | [`docs/results_sms_v2.md`](docs/results_sms_v2.md) |
| Complete project guide (start to end) | [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) |
| **Final paper, 6 pages, IEEE two-column (A4)** | [`docs/paper/paper_final.md`](docs/paper/paper_final.md) -> [`paper_final_ieee.docx`](docs/paper/paper_final_ieee.docx), [`.pdf`](docs/paper/paper_final_ieee.pdf); built by `docs/paper/make_ieee_docx.js`, figures by `docs/paper/make_paper_figures.py` (`docs/paper/figures/`) |
| Longer paper draft (sources of every number in comments, AI-use disclosure) | [`docs/paper/paper_draft.md`](docs/paper/paper_draft.md); 4-page IEEE version [`paper_draft_ieee.pdf`](docs/paper/paper_draft_ieee.pdf) |

## Team
| Member | Area |
|---|---|
| Ritesh Singh | baselines, features, live feature store, pre-payment check, fraud-type categoriser, storage, evaluation, Android app |
| Aditi Yadav | backend API, SHAP explanations, dashboard, SMS parser, latency and load tests, Hindi advice |
| Pareekshit Singh | graph features, GraphSAGE, fusion, graph evidence, dataset v3 |

Contributions go through pull requests from each member's fork `main` to
[`ritesh1145/b.tech_final_year_project`](https://github.com/ritesh1145/b.tech_final_year_project).
