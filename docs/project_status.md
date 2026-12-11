# Project status - full review (10 December 2026, week 14 of ~24; first written 1 November 2026; accounts and SMS checker v2 added 11 December 2026)

**Explainable Temporal-Graph-Based UPI Fraud Detection with Real-Time Pre-Payment Risk Advisory**
Team: Ritesh Singh, Aditi Yadav, Pareekshit Singh. B.Tech final-year project.

This file is for anyone joining the work (a teammate, or a teammate's AI assistant). Read it first: it says what
the project is, what is built, where each piece lives, what the numbers are, what is still open, and who does
what next. Every number here comes from a script in the repo and a `docs/results_*.md` file. How to run the
project is in the [README](../README.md).

---

## 1. What the project is

UPI fraud mostly works by tricking the user into approving a payment themselves (fake collect request,
phishing SMS, fake bank officer). The system checks a payment **at the moment of decision** and:

1. scores the risk from the payment, the user's own history and the network of accounts around the payee;
2. explains the score in plain words (SHAP reasons) and shows the suspicious accounts (graph evidence);
3. names the fraud type (C1-C9, e.g. C1 collect-request scam, C6 account takeover);
4. gives advice that fits the type and the stage (before or after payment), in English and Hindi;
5. stores every check and the user's feedback, so the model can be retrained later.

It only advises. It never touches money, PINs or bank systems.

**Research question.** Does combining transaction-level ML with temporal graph information improve
detection and explainability of UPI fraud, and can it warn before payment within a real-time budget
(p95 < 200 ms)?

**Data is synthetic** (no public dataset has SMS text + user history + an account network). Absolute scores are
optimistic; the step-by-step gains are the claim.

---

## 2. Status by phase (guide's 10 phases)

| Phase | Status | What exists | What is missing |
|---|---|---|---|
| 0. Setup | Done | repo, requirements (incl. torch, pyyaml, redis), `docker-compose.yml`, **`config.yaml` / `config_v3.yaml`**, `ml/run_all.py` (whole pipeline in one command) | - |
| 1. Synthetic dataset | **Done (v3)** | v2: 15k txns / 90 days; **v3: 30k txns, 1,000 users, 180 days, 2% label noise, all 9 fraud types**; passes the "too easy" test; **v3 is the demo and paper dataset (backend default)**; extra test set `data/eval/seed_2500.csv` | - |
| 2. Baselines | **Done** | 4 models, time split, **5 seeds (42-46)**, on v2 and v3; parser accuracy; **XGBoost settings tuned on the validation days** (`ml/tune_xgb.py`, `docs/v3/results_tuning.md`) | - |
| 3. Features + Redis | **Done** | 36 (v2) / 37 (v3) leakage-free features; **live Redis feature store, parity test 0 mismatches (v2 and v3)**; **11 Dec 2026: same result on a real Redis 7.4 server (0 of 450,000 values, read p95 1.1 ms; `docs/v3/results_feature_parity_real.md`)** | - |
| 4. XGBoost + SHAP + API | **Done** | text-only, full-context and **pre-payment (`/api/precheck`)** modes; SHAP stability | - |
| 5. Fraud types + advice | Done | rules -> classifier -> SHAP fallback for C1-C9; playbook EN/HI; Experiment I on v2 and v3 | - |
| 6. Storage + feedback | **Done** | MongoDB storage, feedback, payee reports, reputation, hashing, 7-day SMS TTL; in-memory fallback; **11 Dec 2026: accounts and sign-in (roles user / analyst / admin, Argon2id, revocable tokens, lockout, delete account), every check linked to its account, MongoDB 9.0 installed on Aditi's laptop as a Windows service**; **run against a real MongoDB 7.0 and Redis 7.4 (11 Dec 2026): TTL index present, delete-my-data works, load test p95 43 ms at 4 workers / 100 users** | - |
| 7. Dashboard + Android | **Built** | 6 analysis pages + pre-payment check form; **11 Dec 2026: sign-in, My account and Users pages, dashboard served by the backend and shown inside the app, sign-in screen in the app**; **Android app in Kotlin** (`android/`, `docs/android_app.md`): links, QR, collect requests, SMS, fail-open; **11 Dec 2026: one overall 1.5 s deadline, typed amount forwarded to the UPI app, UPI app name sent with each check; 13 of 13 emulator tests pass** | background SMS and collect-request warnings on a real phone (the foreground checks pass on an OPPO A78, Android 15, 11 Dec 2026) |
| 8. GraphSAGE + fusion | Done | GraphSAGE, fusion, indexed evidence (~30x faster), **live GraphSAGE score fused into `/api/precheck` and `/api/analyze-txn`** (v3 precheck PR-AUC 0.709 -> 0.722, end-to-end check PASS, `docs/v3/results_live_graph.md`), edge importance on request, test-period graph cache for replays, Experiments E and F, explanation quality | - |
| 9. Retraining loop | Done | `ml/retrain.py` (feedback labels, rolling window, shadow model, promote only if the validation gain > 1 std and alerts within budget, rollback), drift (`ml/drift.py`, `GET /api/drift`), Experiment H on a 13-week v3 stream (`docs/v3/results_retrain.md`) | a stream with injected drift (the generator is stationary, so retraining showed no gain) |
| 10. Experiments + paper | **Done** | A, B, C, D, F, G, I, robustness, evaluation checks, SHAP stability, parser accuracy, v2-vs-v3 re-runs, **final 5-seed re-run of all experiments**, **seed_2500 extra test set**, **Experiment G re-run and Locust load test (10 Dec)** | E, H, the paper; real MongoDB / Redis runs |

**Summary.** All the pieces of a live pre-payment check now exist and are connected: phone app or dashboard ->
payment details -> Redis feature store -> precheck model -> SHAP -> fraud type and advice -> storage. What remains
is the real-phone test, the retraining loop, fusing the live GraphSAGE score, real MongoDB/Redis runs, and the paper.

---

## 3. How a check flows through the system

Three ways to check, all returning the same risk card (`AnalyzeResponse`) and all stored:

| Mode | Endpoint | Input | Model |
|---|---|---|---|
| `precheck` | `POST /api/precheck` | user, payee UPI id, amount, channel (QR / link / collect / typed), app, device, optional message | `xgb_precheck.joblib`: payment details + 14 live history/graph features from Redis, calibrated |
| `text_only` | `POST /api/analyze-sms` | any SMS text | `xgb_text.joblib`: 10 SMS features |
| `full_context` | `GET /api/analyze-txn/{txn_id}` | a test-period transaction from the dataset | `xgb_abc.joblib`: 36 features + graph evidence |

```
input -> features (parser / Redis feature store / features.csv)
      -> XGBoost probability -> risk band (Low / Medium / High; precheck: calibrated)
      -> SHAP TreeExplainer       -> top reasons in plain words
      -> graph evidence           (full-context mode; indexed, ~1 ms)
      -> category_service         -> fraud type C1-C9, stage (pre/post payment), severity, advice EN/HI
      -> storage                  -> MongoDB or in-memory: prediction, features, SHAP, text for 7 days
      -> /ws/alerts               -> Medium+ checks pushed to the live alerts page
```

`config.yaml` (v2) or `config_v3.yaml` (v3) decides which dataset, models and output folders every script and the
backend use. **The backend defaults to `config_v3.yaml`** (`backend/main.py`); the ml scripts still default to
`config.yaml`, so set `UPI_CONFIG=config_v3.yaml` for v3 runs. The configs also hold the tuned XGBoost settings
(`xgb:`) and the risk-band rule (`risk:`).

---

## 4. What is built and how well it works

### 4.1 Datasets
| | v2 (`ml/generate_v2.py`) | v3 (`ml/generate_v3.py`, Pareekshit) |
|---|---|---|
| Size | 15,000 txns, 400 users, 90 days | 30,000 txns, 1,000 users, 180 days |
| Fraud | 10.1%, 6 patterns | 7.4% incl. 2% label noise (`upi_v3_noise_ids.csv`), all 9 types incl. C2 fake payment proof, C5 QR swap, C7 investment scam, mule rings that forward money |
| Split | train 0-59, val 60-74, test 75-89 | train 0-119, val 120-149, test 150-179 |
| Best single rule F1 (must be < 0.5) | 0.605 (scam-word payee) - fails | 0.222 - passes |
| Results | `docs/results*.md` | `docs/v3/`, comparison in `docs/results_v3.md` |

### 4.2 Features
36 features (37 on v3), computed in time order with no future leakage: A = SMS/payment (22), B = user history (6),
C = graph (8; v3 adds `g_vpa_out_txn_24h`). Offline: `ml/features/build_features.py`, `ml/graph/graph_features.py`.
Live: `ml/features/live_features.py` keeps the B and C features as running state in Redis (keys `feat:*`).

### 4.3 Main results (test period, mean of 5 seeds, tuned XGBoost; re-run by Ritesh, 10 Dec 2026)
Sources: `docs/results.md`, `docs/results_fusion.md`, `docs/results_precheck.md` (v2) and the same files in
`docs/v3/`. These are the numbers for the paper and the README (agreed set, 11 Dec 2026). The earlier 3-seed,
untuned numbers (INDIACom draft, `docs/results_v3.md`) were slightly lower on v3 and are no longer quoted.

Two kinds of number appear in the docs; always say which one is meant:
- **Model comparison** (table below): each model trained and evaluated offline, mean of 5 seeds.
- **Live system**: what `POST /api/precheck` runs, the precheck XGBoost fused with the live GraphSAGE score and
  calibrated (`results_live_graph.md`): PR-AUC **0.971 (v2) / 0.722 (v3)**, mean of 5 seeds; the deployed v3
  model (seed 42) goes 0.706 -> 0.722. The "XGBoost alone" row there (0.970 / 0.709) is the same model as the
  precheck row below (0.973 / 0.713); only the calibration precision differs (float64 in `fusion_live.py`, float32
  in `train_precheck_model.py`).

| Model | v2 PR-AUC | v3 PR-AUC | v3 F1 |
|---|---|---|---|
| LogReg A+B+C | 0.956 | 0.671 | 0.653 |
| Random Forest A+B+C | 0.988 | 0.744 | 0.766 |
| **XGBoost A+B+C (full-context mode)** | **0.993** | **0.753** | 0.759 |
| LightGBM A+B+C | 0.994 | 0.738 | 0.759 |
| XGBoost A (SMS only) | 0.928 | 0.636 | 0.629 |
| XGBoost A+B (+ history) | 0.975 | 0.702 | 0.696 |
| GraphSAGE (graph + amount/time) | 0.873 | 0.688 | 0.690 |
| XGBoost A+B+C + GraphSAGE fusion | 0.993 (w = 1.00) | **0.763** (w = 0.80) | **0.777** |
| **Precheck model (before the SMS exists)** | **0.973** | **0.713** | 0.712 (at High) |
| Live system: precheck + live GraphSAGE fusion (`results_live_graph.md`) | 0.971 | 0.722 | - |

- **Main claim (ablation):** history adds +0.047 (v2) / +0.066 (v3) PR-AUC over SMS-only, graph features another
  +0.018 / +0.051. On v3 GraphSAGE fusion adds +0.010 on top of the hand-made graph features (on v2 validation picks
  w = 1.00, i.e. it adds nothing).
- **v3 drop is mostly label noise:** scored against the true labels, the 3-seed XGBoost A+B+C had PR-AUC 0.936 on
  v3 (`docs/results_v3.md`; not re-run with the tuned settings).
- **Checking before paying costs little:** precheck vs full model on the same payments 0.973 vs 0.992 (v2),
  0.713 vs 0.738 (v3).
- Robustness (v2): removing sender headers, easy text cues or all SMS features costs <= 0.002 PR-AUC.

### 4.4 Fraud type and advice (Experiment I, macro-F1)
| Mode | v2 | v3 |
|---|---|---|
| Text-only, combined (rules > model > SHAP) | 0.711 | 0.612 |
| Full context, combined | 0.977 | 0.938 |
| Precheck classifier (model alone) | 0.766 | 0.920 |

Advice before and after payment in English and Hindi (`backend/playbooks/playbook_v1.json`); after payment the
recovery steps come first (1930, cybercrime.gov.in, bank).

### 4.5 Graph side (Pareekshit)
Numbers from v3 (`config_v3.yaml`), 10-11 Dec 2026, Pareekshit's laptop (4 CPUs, Windows 10, Python 3.12) unless noted.

| Piece | File | Result |
|---|---|---|
| GraphSAGE (Experiment C) | `ml/graph/train_graphsage.py` | test PR-AUC 0.688 ± 0.012 (graph structure only 0.624); recall 1.0 on Mule Fan-In / Forwarding / Shared-Device Ring (`docs/v3/results_gnn.md`) |
| Tuning | `ml/graph/tune_graphsage.py` | hidden size, layers, neighbours, learning rate on validation PR-AUC; no setting beat the current one by more than 1 std, so the model is unchanged (`docs/v3/results_gnn_tuning.md`) |
| Fusion (Experiment D) | `ml/fusion.py` | XGBoost A+B+C 0.753 -> fused 0.763 PR-AUC; without hand-made graph features 0.702 -> 0.753 (`docs/v3/results_fusion.md`) |
| Live GraphSAGE score fused into the API | `ml/graph/live_score.py`, `ml/fusion_live.py`, `backend/services/graph_service.py` | precheck PR-AUC 0.709 -> 0.722, recall at High 0.659 -> 0.676, alerts 0.102 -> 0.080; end-to-end check PASS, 4,496 / 4,496 fused, p95 32.8 ms (`docs/v3/results_live_graph.md`, `results_precheck_check.md`) |
| Replays (dashboard) | `GraphScorer` cache | every test-period day prepared at start-up, cache = test period + "now" (pinned); 300 / 300 replays over all 30 test days fused (`docs/results_latency.md`, Aditi); 300 random replays right after start-up: 76 / 300 fused before (8-day cache) -> 300 / 300 after; cost 34.6 MB of embeddings, 30 test days prepared in 13.1 s in the background after "now" is ready; "now" scores identical (`docs/v3/results_replay_fusion.md`) |
| Evidence subgraph, indexed | `ml/graph/evidence.py` (`EventIndex`) | identical output on every test txn, ~1 ms instead of ~15-45 ms (`docs/results_graph_speed.md`) |
| Edge importance, on request | `ml/graph/edge_importance.py`, `GET /api/graph-importance/{txn_id}` | not inside any check any more; identical output on all 4,998 test txns (`docs/v3/results_importance_parity.md`); first request p95 322 ms, cached 2.0 ms, analyze-txn p95 26 ms (`docs/results_latency.md`, Aditi); runs in one dedicated thread (memory flat: 600 -> 619 MB over the parity run) |
| Explanation quality | `ml/graph/explanation_quality.py` | all 11 fraud scenarios: top-5 edges are earlier fraud links 57% of the time vs 9% base rate; removing them moves the score 72x more than 5 random edges (`docs/v3/results_explanation_quality.md`) |
| Experiment E (precision@k) | `ml/evaluation/precision_at_k.py` | pre-payment, fused: precision@100 1.000, @500 0.476 (best possible 0.646) (`docs/v3/results_precision_at_k.md`) |
| Experiment F (ring accounts) | `ml/graph/experiment_f.py` | 5 seeds, 21 test txns: precision@3 0.683 ± 0.080 vs 0.342 random; 46 txns incl. validation days 0.575 ± 0.053 vs 0.304 (`docs/v3/results_gnn.md`) |
| Drift + retraining (Experiment H) | `ml/drift.py`, `ml/retrain.py` | 13-week stream: never 0.662, weekly 0.661, on drift 0.662 PR-AUC; the stream never drifted (max score PSI 0.055), the gate blocked 55 candidates (`docs/v3/results_retrain.md`) |
| Paper | `docs/paper/graph_sections.md`, `ml/graph/paper_figures.py` | graph, GraphSAGE, fusion, explanations, Experiments C/D/E/F/H; figures `docs/images/architecture.png`, `evidence_importance.png`, `retrain_weekly.png` |

### 4.6 Live feature store and pre-payment check (Ritesh)
| Piece | File | Result |
|---|---|---|
| Live feature store | `ml/features/live_features.py`, `backend/services/features.py` | parity 0 mismatches of 210,000 (v2) / 450,000 (v3) values; read 0.5 ms, write 0.7 ms (fakeredis); **real Redis 7.4 (Docker, 11 Dec 2026): 0 of 450,000, read p95 1.10 ms, write p95 1.14 ms** (`docs/v3/results_feature_parity_real.md`) |
| Precheck model | `ml/train_precheck_model.py`, `ml/models/xgb_precheck.joblib` | 26 features (31 on v3), isotonic calibration, Medium/High thresholds from validation by `ml/risk.py` (config `risk:`): High = precision 0.8; Medium = recall 0.9 **capped by a 10% alert budget** (v3: 10.7% of test payments Medium+, recall 0.720; without the cap 76%) |
| `POST /api/precheck` | `backend/services/precheck_service.py` | end-to-end over every test payment: 0 feature mismatches, identical scores, all 4,496 v3 checks fused; server p95 24.9 ms (v2) / 32.8 ms (v3) in memory; **real MongoDB 7.0 + Redis 7.4 (11 Dec 2026): PASS, 0 of 139,376 mismatches, p95 22.8 ms** (`docs/v3/results_precheck_check_real.md`) |

At startup the API loads the dataset history into the feature store in the background (~10 s); until then
precheck answers 503. Docs: `docs/feature_store.md`, `docs/precheck.md`, `docs/results_precheck*.md`.

### 4.6a Extra test set: seed_2500 (Ritesh)
`ml/convert_seed.py` turns the 2,500 old v1 seed records (other generator, other templates, banks and amounts;
never used for training or thresholds) into SMS; `ml/evaluation/seed_eval.py` sends every one through
`POST /api/analyze-sms`. Report: `docs/results_seed2500.md` (v2) and `docs/v3/results_seed2500.md`.

| Text model | PR-AUC | Recall (Medium+) | False alarms on legit SMS (Medium+) |
|---|---|---|---|
| v2 | 0.800 | 0.897 | 47.1% |
| v3 (demo model) | 0.654 | 0.655 | **75.4%** |

**Limitation:** the text-only model does not generalise to SMS written differently from its training data. It
flags three in four legitimate messages of the other generator; "High-Value Unauthorized Drain" is almost never
flagged (8.9% Medium+). Keep this in the paper's limitations.

**Fixed for the app, 11 Dec 2026 (Aditi): SMS checker v2** (`ml/sms/`, `docs/results_sms_v2.md`). Message-level
labels (is the text itself a scam?), 33 new features, a realistic corpus of bank / app / scam SMS and a safe-message
rule. Mean of 5 seeds: seed_2500 safe SMS flagged 66.6% -> 2.9% and scams caught 90.5% -> 98.8%; corpus templates
never seen in training 79.1% -> 6.3% flagged, 91.2% caught. Deployed in `/api/analyze-sms` (`xgb-sms-v2`); the
fraud-type classifier still reads the v1 features. Open: a real labelled SMS set from phones.

### 4.6b Android app (Ritesh)
Kotlin app in `android/` (package `com.payshield.app`, Android 7.0+): checks `upi://pay` links and UPI QR codes
before the PIN, warns about collect-request notifications and bank/UPI SMS, shows level, fraud type, three reasons
and advice (English / Hindi), sends cancelled / paid anyway / reported back, and **fails open** after 1.5 s.
Build, demo and emulator results: `docs/android_app.md`.

11 Dec 2026 (Ritesh): three bugs fixed and re-tested on the emulator (Pixel 7a, API 36), 13 of 13 tests pass:
- **Deadline:** 1.5 s is now one overall limit (`Api.withDeadline`); before, a slow server that trickled bytes kept
  the check screen waiting over 10 s. Now "Couldn't verify" shows about 2.1 s after the launch command.
- **Amount:** an amount typed for a QR code without one is now put into the link given to the UPI app; all other
  parameters (`pa`, `pn`, `tn`, `cu`, ...) are kept.
- **UPI app:** each check sends the app the user pays with (setting, else the last app used, else the only one
  installed, else GPay), so the model's `a_app_*` features are filled; a collect request uses the app that showed it.
- Found while testing: on Android 11+ "Pay anyway" found no UPI app (`<queries>` lacked `host="pay"`); fixed.
- **Real phone (OPPO A78 CPH2565, Android 15, 11 Dec 2026, `docs/android_app.md`):** payment link High C8, Don't pay,
  Report, Hindi advice, SMS check in the app (High C3), fail-open with the server stopped, QR scan asks for a missing
  amount, and "Pay anyway" into GPay with payee, typed amount and note all pass. **Not done:** demo QR scans,
  background SMS and collect-request warnings (permissions not granted, no second phone), PhonePe / Paytm (their own
  login / app lock). So the app is tested on a real phone for the foreground checks only.

### 4.7 Explainability, parser and latency (Aditi)
| Work | Script | Result |
|---|---|---|
| SMS parser accuracy | `ml/evaluation/parser_eval.py` | all five fields correct: holdout 0.53 (v1) -> 0.60 (v2) -> 0.67 (v3); Pareekshit's blind set 0.33 (v2, blind) -> 0.93 (v3, written from those errors, so no longer blind); **v3 changes 0 fields on all 90,200 dataset SMS** (v2, v3, stream), so model inputs are unchanged (10 Dec 2026). **Honest blind score (11 Dec 2026, Ritesh's `sms_parser_blind2.csv`, v3 unchanged after it): all five fields 0.50** (v2: 0.47); amount, VPA and link 1.00, txn_type 0.60, urgency recall 0.29 |
| Experiment G latency | `ml/evaluation/latency_test.py` | re-run 11 Dec 2026 on v3 with the live GraphSAGE fusion and edge importance on request (`docs/results_latency.md`): one check, stage-sum p95 9.8 ms text-only, **15.1 ms precheck** (fusion 0.7 ms, 300/300 fused), 23.4 ms full context; replays over all 30 test days 300/300 fused; one HTTP user p95 28 ms; one worker meets p95 < 200 ms up to 20 checks/s, four workers up to 60. Edge importance for the graph view: first request p95 322 ms, cached 2.0 ms |
| Locust load test | `ml/evaluation/locustfile.py`, `load_test.py` | 11 Dec 2026, v3, fusion + importance on request: one worker 10 / 50 users p95 29 / 190 ms, 100 users saturate (41.0 checks/s, 27.7% would fail open); 4 workers 10 / 50 / 100 users p95 22 / 33 / 71 ms, 65.1 checks/s, 0 errors, 0% fail-open (`docs/results_load.md`) |
| SHAP stability | `ml/evaluation/shap_stability.py` | SHAP exact; top-3 reasons overlap 0.85-0.87 across seeds; full model stable to +-5% amounts |
| Dashboard | `frontend/` | Sign in, Analyze (SMS / replay / precheck), Live alerts, History, Review queue, Graph view, Trends & models, Users, My account; served by the backend on port 8000 after `npm run build` |
| Accounts | `backend/services/auth.py` | email + password, Argon2id hashes, tokens stored as SHA-256 (30 days, revocable), roles user / analyst / admin, 5-failure lockout; 20 access rules pass in an API test and a browser run on the real MongoDB (11 Dec 2026) |

### 4.8 API (`backend/main.py`)
| Method | Path | Does |
|---|---|---|
| GET | `/api/health` | models, storage, categoriser, graph importance, precheck and feature-store status |
| POST | `/api/precheck` | check a payment before paying |
| POST | `/api/analyze-sms` | score a pasted SMS |
| GET | `/api/analyze-txn/{txn_id}`, `/api/samples` | replay a test-period txn |
| POST | `/api/feedback`, `/api/report-vpa` | label a check; report a payee |
| GET | `/api/entity/{vpa}/risk`, `/api/graph/{vpa}` | payee reputation; payee graph |
| PATCH / POST | `/api/predictions/{id}/action` | what the user did (POST for Android) |
| GET | `/api/predictions/{id}`, `/api/history`, `/api/history/{id}`, `/api/stats`, `/api/trends`, `/api/models` | stored checks and dashboard data |
| DELETE | `/api/users/{id}/data` | delete a dataset user's data (admin) |
| POST | `/api/auth/register`, `/login`, `/logout`, `/password` | accounts and sign-in |
| GET / PATCH / DELETE | `/api/auth/me` | own profile; delete own account and data |
| GET / PATCH | `/api/admin/users`, `/api/admin/users/{id}` | list accounts, change role, disable (admin) |
| WS | `/ws/alerts?token=` | live push of Medium+ checks (analysts and admins) |

Every endpoint except health and sign-in needs `Authorization: Bearer <token>` (`AUTH=off` turns this off for the
offline experiment scripts, which set it themselves).

---

## 5. Repository map
```
backend/            FastAPI app: main.py, schemas.py, services/ (ml_service, precheck_service, features,
                    sms_parser, category_service, graph_service, storage, results_service, scoring), playbooks/
frontend/           React + Vite dashboard (src/pages, src/components, src/services/api.js)
android/            Kotlin phone app (docs/android_app.md)
ml/                 config.py, generate_v2.py, generate_v3.py, train_baselines.py, train_text_model.py,
                    train_precheck_model.py, fusion.py, explain_global.py, risk.py, tune_xgb.py, run_all.py,
                    convert_seed.py
ml/features/        build_features.py (offline), live_features.py (Redis feature store)
ml/graph/           graph_features, train_graphsage, evidence, edge_importance, embedding_cache, live_score, experiment_f
ml/categorize/      taxonomy, rules, categorizer, train_categorizer
ml/evaluation/      evaluate, parser_eval, latency_test, locustfile, load_test, shap_stability, feature_parity, evidence_parity,
                    precheck_check, seed_eval
ml/models/          v2 models; ml/models/v3/ for v3
data/raw/           upi_v2.csv, upi_v3.csv (+ upi_v3_noise_ids.csv)
data/processed/     v2 features; data/processed/v3/ for v3
data/eval/          hand-labelled SMS for the parser; seed_2500.csv (extra test set)
docs/               results_*.md (v2), docs/v3/ (v3), design docs, images
config.yaml         v2 paths, split, seeds        config_v3.yaml  the same for v3
```

---

## 6. Git workflow (team rules)
- Everyone works on **`main` of their own fork only. No feature branches.**
- Fork `main` -> pull request to `ritesh1145/b.tech_final_year_project` `main`; Ritesh merges.
- Before starting: `git pull upstream main` (upstream = Ritesh's repo), then `git push origin main`.
- AI assistants must **not** run `git add`, `commit` or `push`; each person does git themselves.

---

## 7. Known issues and limitations
1. ~~Live GraphSAGE score is not fused into the API~~ **Fixed 10 Dec 2026 (Pareekshit):** `/api/precheck` and
   `/api/analyze-txn` use the fused, calibrated XGBoost + GraphSAGE score (v3 weights 0.7 / 0.8 for XGBoost) and fall
   back to XGBoost alone if the graph score is late or missing (`/api/health` -> `graph_score`). End-to-end check:
   4,496 of 4,496 v3 test prechecks fused, scores identical to the offline pipeline, p95 32.8 ms
   (`docs/v3/results_precheck_check.md`).
2. ~~MongoDB and Redis never tested on real servers~~ **Fixed 11 Dec 2026 (Ritesh):** with `docker compose up -d`
   (MongoDB 7.0.50, Redis 7.4.12) feature parity is 0 of 450,000, the end-to-end precheck check passes (p95 22.8 ms),
   and Locust gives p95 69 / 28 / 43 ms for 1 worker-50 users / 4-50 / 4-100, 0 errors, 0% fail-open - faster than
   in memory (`docs/results_load.md`, last section). The raw-SMS collection has its 7-day TTL index
   (`created_at`, 604,800 s) and "delete my data" removes the user's records from MongoDB. With a shared Redis, load
   the history with one worker first, then start more workers (README, demo checklist).
3. **Precheck Medium band on v3 (fixed).** The guide rule alone (Medium = recall >= 0.9) flagged ~76% of v3 test
   payments; a 10% alert budget (`ml/risk.py`, config `risk.alert_budget`) now caps it: 10.7% Medium+, recall 0.720.
   The cost is lower recall at Medium; both versions are reported in `docs/v3/results_precheck.md`.
4. **Demo dates:** the data ends 29 Jun 2026 (v2) / 27 Sep 2026 (v3); a check made "now" sees a long gap since the
   user's last payment. Use `timestamp` in `/api/precheck` to replay inside the data period. The Android app and
   the Locust test always send "now" (no timestamp), as a real phone would; for the demo this mainly makes
   `b_hours_since_last` large. The app's checks enter the live history only when the user pays (known issue 11).
5. **Edge importance needs torch (fixed on Aditi's laptop).** torch 2.15 (CPU) and torch_geometric 2.8.1 are in
   `requirements.txt` and installed in `venv312`; `/api/health` reports `graph_importance: true` (10 Dec 2026).
   On a laptop without torch the API still runs and only the edge importance is missing.
6. ~~Edge importance is too slow for the live path~~ **Fixed 11 Dec 2026 (Pareekshit):** `/api/analyze-txn` no
   longer computes it; the graph view calls `GET /api/graph-importance/{txn_id}` (first request p95 322 ms, cached
   2.0 ms, latency re-run 11 Dec). The graph cache now holds the whole test period, so replays over all 30 test
   days are fused (300/300). Locust with 4 workers and 100 users: p95 71 ms, 0% fail-open.
   Follow-up (Pareekshit, 11 Dec): running the importance gradient pass in the web server's request threads made
   memory grow by ~0.3 MB per request; it now runs in one dedicated thread (flat over all 4,998 test transactions).
7. **Parser (v3, 10 Dec 2026):** lakh / crore amounts, "postpaid" read as a debit, Hinglish / Devanagari debit and
   credit wording, bill receipts and bare website links are fixed. Still open: some urgency wording ("expire
   tonight", "disconnected today", "in 24 hrs"), mandate / AutoPay notices read as requests. The second blind set
   (11 Dec 2026, 30 SMS by Ritesh) confirms this: all five fields 0.50; the misses are txn_type on AutoPay mandates,
   refunds, card spends and scam offers, and urgency wording (recall 0.29). Left unfixed so that the blind number
   stays honest; fixing it needs a third blind set afterwards. Parser `txn_type` decides pre/post-payment advice.
8. **Text model is amount-sensitive** (+-5% amount changes its band on 10.8% of flagged checks); v3 SMS-only (A)
   PR-AUC is 0.636 (5 seeds; the old 3-seed number was 0.629).
9. **Payee reputation** is shown as a warning but is not a model feature yet.
10. **shap 0.52 pitfall:** `TreeExplainer.expected_value` is 0 until `shap_values()` is called once. The API is
    correct; new code must read it after the call.
11. **Fixed (Ritesh, 11 Dec 2026).** (a) "Delete my data" now also removes the user's live history from the feature
    store: `feat:user:<hash>`, `:ts`, `:payees`, the user's hash in every payee's payer set and recent payments and in
    every device's user set, and any payment still waiting (response field `feature_store`). (b) `/api/precheck` has
    a new field `defer_record`. With it, the payment is held for 30 minutes and enters the history only when the
    action `paid` or `paid_anyway` arrives; `cancelled` drops it. The Android app sends `defer_record: true` and
    reports `paid` (Low) or `paid_anyway` (Medium or higher) on "Continue to pay". Without the field nothing changes,
    so the tests, Locust and every reported number use the same path as before. Checked: 9 of 9 API checks pass on
    in-memory and on real Redis 7.4; the end-to-end check still passes (0 / 139,376 mismatches, 4,496 of 4,496
    fused); on the emulator a cancelled link left the payee unseen, and "Continue to pay" then recorded it.
12. **Accounts (11 Dec 2026):** no e-mail verification or password reset by e-mail; plain HTTP on the local network
    (a public deployment needs HTTPS); the sign-in APK is not yet tested on a phone. Deleting an account (`DELETE /api/auth/me`) also clears the linked
    UPI user's feature-store history, using Ritesh's `forget_user`.

---

## 8. What each person does next

| Weeks | Aditi (backend / frontend / latency) | Ritesh (ML / features / storage) | Pareekshit (graph) |
|---|---|---|---|
| 9-11 | re-run Experiment G on the merged code incl. precheck and edge importance; switch the demo to v3 once agreed | real MongoDB + Redis run; precheck Medium band with an alert budget; parser-feature parity for the text model | `graph_score()` hook and fusion into `/api/precheck`; Experiment E (precision@k for the review queue); 30-SMS blind parser set |
| 12-16 | Locust test at 10 / 50 / 100 users on `/api/precheck`; start the Android app | retraining loop (Phase 9, Experiment H): `ml/retrain.py`, shadow mode, drift monitoring | graph-explanation quality on all v3 scenarios; GraphSAGE tuning on v3; paper figures |
| 17-19 | Android app: `upi://` links, QR scan, collect-request warning, calls `/api/precheck`, fails open | final re-runs of all experiments with 3-5 seeds on v3 | graph sections of the paper; demo graphs |
| 20-24 | paper (system, latency, explainability) | paper (data, models, results), merges all sections | paper (graph, GNN) |

**Decisions taken:** v3 is the demo and paper dataset (backend default); the Android app is native Kotlin.
**Proposed (11 Dec 2026, Ritesh; team to agree):** the paper and README report the 5-seed tuned numbers of section
4.3 for the model comparison and the fused live model (0.722) for the live system, each labelled.

**Next (from 11 Dec 2026).** Aditi's and Pareekshit's parts of the table above are done. Still open:

| Who | What |
|---|---|
| Aditi | done: blind2 parser evaluation (all five fields 0.50, `docs/results_parser.md` section 1c); Hindi advice reviewed, 3 phrases made more natural (a native speaker's read before the demo is still welcome) |
| Aditi / Ritesh | install the sign-in APK (`PayShield.apk`) on a phone and repeat the foreground checks signed in |
| Team | collect 50-100 real bank / UPI SMS each (masked), label safe / scam, run them through the SMS checker v2 (`docs/results_sms_v2.md`) |
| Team | (decided 11 Dec 2026) no online hosting: free plans were too small for the graph model (~630 MB measured on the laptop); see `PROJECT_GUIDE.md` section 25 |
| Ritesh | finish the real-phone rows still open (demo QR codes, background SMS, a real collect request and its notification wording, PhonePe / Paytm; `docs/android_app.md`); these need the phone |
| Pareekshit | done 11 Dec 2026: graph method and results sections of `paper_draft.md` checked against the result files, all numbers match (SHAP stability now labelled as v2) |
| Team | paper: references now have pages and DOIs (Crossref, 11 Dec 2026; [11] still needs its pages); AI-use disclosure drafted, confirm it; ask Dr. Swati Singal whether the guides are co-authors; **final 6-page IEEE paper done (11 Dec 2026): `docs/paper/paper_final.md` -> `paper_final_ieee.docx/.pdf`, 5-seed numbers, Android, load test and real Redis/MongoDB included, written in past tense / present perfect; e-mail copy in the team's `paper\Final` folder.** Everything about the project in one file: `PROJECT_GUIDE.md`. Demo: 4 workers need ~3.5 GB, use 2 on an 8 GB laptop (README demo checklist) |
