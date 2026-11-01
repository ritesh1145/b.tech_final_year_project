# Project status - full review (1 November 2026, week 9 of ~24)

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
| 0. Setup | Done | repo, requirements (incl. torch, pyyaml, redis), `docker-compose.yml`, **`config.yaml` / `config_v3.yaml`** | - |
| 1. Synthetic dataset | **Done (v3)** | v2: 15k txns / 90 days; **v3: 30k txns, 1,000 users, 180 days, 2% label noise, all 9 fraud types**; passes the "too easy" test | team decision: v2 or v3 for the demo and paper |
| 2. Baselines | Done | 4 models, time split, 3 seeds, on v2 and v3; parser accuracy | hyper-parameter tuning |
| 3. Features + Redis | **Done** | 36 leakage-free features; **live Redis feature store, parity test 0 mismatches (v2 and v3)** | test on a real Redis server (only fakeredis so far) |
| 4. XGBoost + SHAP + API | **Done** | text-only, full-context and **pre-payment (`/api/precheck`)** modes; SHAP stability | - |
| 5. Fraud types + advice | Done | rules -> classifier -> SHAP fallback for C1-C9; playbook EN/HI; Experiment I on v2 and v3 | - |
| 6. Storage + feedback | Built | MongoDB storage, feedback, payee reports, reputation, hashing, 7-day SMS TTL; in-memory fallback | **never run against a real MongoDB** |
| 7. Dashboard + Android | Web done | 6 dashboard pages + pre-payment check form | **Android app not started** |
| 8. GraphSAGE + fusion | Mostly | GraphSAGE, fusion, **indexed evidence (~30x faster), edge importance, embedding cache, live score, Experiment F** | live GraphSAGE score not yet fused into the API |
| 9. Retraining loop | Not started | stored checks + labels exist to build on | `ml/retrain.py`, shadow mode, drift monitoring |
| 10. Experiments + paper | Partly | A, B, C, D, F, G, I, robustness, evaluation checks, SHAP stability, parser accuracy, v2-vs-v3 re-runs | E, H, final seeds, Locust test, the paper |

**Summary.** All the pieces of a live pre-payment check now exist and are connected: payment details ->
Redis feature store -> precheck model -> SHAP -> fraud type and advice -> storage. What remains is the phone app,
the retraining loop, fusing the live GraphSAGE score, real MongoDB/Redis runs, and the paper.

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

`config.yaml` (v2, default) or `config_v3.yaml` (set `UPI_CONFIG=config_v3.yaml`) decides which dataset,
models and output folders every script and the backend use.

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

### 4.3 Main results (test period, mean of 3 seeds)
| Model | v2 PR-AUC | v3 PR-AUC | v3 F1 |
|---|---|---|---|
| LogReg A+B+C | 0.956 | 0.671 | 0.653 |
| Random Forest A+B+C | 0.988 | 0.745 | 0.767 |
| **XGBoost A+B+C (full-context mode)** | **0.993** | **0.736** | 0.760 |
| LightGBM A+B+C | 0.994 | 0.737 | 0.758 |
| XGBoost A (SMS only) | 0.929 | 0.629 | 0.630 |
| XGBoost A+B (+ history) | 0.975 | 0.693 | 0.700 |
| GraphSAGE (graph + amount/time) | 0.876 | 0.684 | 0.691 |
| XGBoost A+B+C + GraphSAGE fusion | 0.993 | **0.754** | **0.780** |
| **Precheck model (before the SMS exists)** | **0.971** | **0.696** | - |

- **Main claim (ablation):** history adds +0.046 (v2) / +0.064 (v3) PR-AUC over SMS-only, graph features another
  +0.018 / +0.043. On v3 GraphSAGE fusion adds +0.018 on top of the hand-made graph features (on v2 it added nothing).
- **v3 drop is mostly label noise:** scored against the true labels, XGBoost A+B+C has PR-AUC 0.936 on v3.
- **Checking before paying costs little:** precheck vs full model on the same payments 0.971 vs 0.992 (v2),
  0.696 vs 0.720 (v3).
- Robustness (v2): removing sender headers, easy text cues or all SMS features costs <= 0.002 PR-AUC.

### 4.4 Fraud type and advice (Experiment I, macro-F1)
| Mode | v2 | v3 |
|---|---|---|
| Text-only, combined (rules > model > SHAP) | 0.711 | 0.621 |
| Full context, combined | 0.977 | 0.928 |
| Precheck classifier (model alone) | 0.766 | - |

Advice before and after payment in English and Hindi (`backend/playbooks/playbook_v1.json`); after payment the
recovery steps come first (1930, cybercrime.gov.in, bank).

### 4.5 Graph side (Pareekshit)
| Piece | File | Result |
|---|---|---|
| Evidence subgraph, indexed | `ml/graph/evidence.py` (`EventIndex`) | identical output on every test txn, ~1 ms instead of ~15-45 ms (`docs/results_graph_speed.md`) |
| Edge importance (gradient saliency) | `ml/graph/edge_importance.py` | +37 ms mean / 79 ms p95 per check; needs torch; `GRAPH_IMPORTANCE=0` turns it off |
| Embedding cache + live score | `ml/graph/embedding_cache.py`, `ml/graph/live_score.py` | 0.26 ms median per check, refresh 2.5 s; live PR-AUC 0.727 (v3) |
| Experiment F (v3) | `ml/graph/experiment_f.py` | importance finds true ring accounts: precision@3 0.60 vs 0.34 random |

### 4.6 Live feature store and pre-payment check (Ritesh)
| Piece | File | Result |
|---|---|---|
| Live feature store | `ml/features/live_features.py`, `backend/services/features.py` | parity 0 mismatches of 210,000 (v2) / 450,000 (v3) values; read 0.5 ms, write 0.7 ms (fakeredis) |
| Precheck model | `ml/train_precheck_model.py`, `ml/models/xgb_precheck.joblib` | 26 features, isotonic calibration, Medium/High thresholds from validation |
| `POST /api/precheck` | `backend/services/precheck_service.py` | end-to-end over every test payment: 0 feature mismatches, identical scores, server p95 7 ms (v2) / 12 ms (v3) |

At startup the API loads the dataset history into the feature store in the background (~10 s); until then
precheck answers 503. Docs: `docs/feature_store.md`, `docs/precheck.md`, `docs/results_precheck*.md`.

### 4.7 Explainability, parser and latency (Aditi)
| Work | Script | Result |
|---|---|---|
| SMS parser accuracy | `ml/evaluation/parser_eval.py` | all fields correct on 30 unseen real-world-style SMS: 0.53 -> 0.60 (parser v2); model inputs unchanged |
| Experiment G latency | `ml/evaluation/latency_test.py` | single check p95 117 -> 39 ms (27 Oct; graph evidence and precheck are faster since, re-run pending) |
| SHAP stability | `ml/evaluation/shap_stability.py` | SHAP exact; top-3 reasons overlap 0.85-0.87 across seeds; full model stable to +-5% amounts |
| Dashboard | `frontend/` | Analyze (SMS / replay / precheck), Live alerts, History, Review queue, Graph view, Trends & models |

### 4.8 API (`backend/main.py`)
| Method | Path | Does |
|---|---|---|
| GET | `/api/health` | models, storage, categoriser, graph importance, precheck and feature-store status |
| POST | `/api/precheck` | check a payment before paying |
| POST | `/api/analyze-sms` | score a pasted SMS |
| GET | `/api/analyze-txn/{txn_id}`, `/api/samples` | replay a test-period txn |
| POST | `/api/feedback`, `/api/report-vpa` | label a check; report a payee |
| GET | `/api/entity/{vpa}/risk`, `/api/graph/{vpa}` | payee reputation; payee graph |
| PATCH | `/api/predictions/{id}/action` | what the user did |
| GET | `/api/predictions/{id}`, `/api/history`, `/api/history/{id}`, `/api/stats`, `/api/trends`, `/api/models` | stored checks and dashboard data |
| DELETE | `/api/users/{id}/data` | "delete my data" |
| WS | `/ws/alerts` | live push of Medium+ checks |

---

## 5. Repository map
```
backend/            FastAPI app: main.py, schemas.py, services/ (ml_service, precheck_service, features,
                    sms_parser, category_service, graph_service, storage, results_service, scoring), playbooks/
frontend/           React + Vite dashboard (src/pages, src/components, src/services/api.js)
ml/                 config.py, generate_v2.py, generate_v3.py, train_baselines.py, train_text_model.py,
                    train_precheck_model.py, fusion.py, explain_global.py
ml/features/        build_features.py (offline), live_features.py (Redis feature store)
ml/graph/           graph_features, train_graphsage, evidence, edge_importance, embedding_cache, live_score, experiment_f
ml/categorize/      taxonomy, rules, categorizer, train_categorizer
ml/evaluation/      evaluate, parser_eval, latency_test, shap_stability, feature_parity, evidence_parity, precheck_check
ml/models/          v2 models; ml/models/v3/ for v3
data/raw/           upi_v2.csv, upi_v3.csv (+ upi_v3_noise_ids.csv)
data/processed/     v2 features; data/processed/v3/ for v3
data/eval/          hand-labelled SMS for the parser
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
1. **Live GraphSAGE score is not fused into `/api/precheck` or `/api/analyze-txn`** (`live_score.py` works on its own).
2. **MongoDB and Redis never tested on real servers** (in-memory mongomock / fakeredis only; Docker not installed on Aditi's laptop).
3. **Precheck Medium band on v3** covers ~70% of payments (guide rule: Medium = recall >= 0.9); needs an alert budget.
4. **Demo dates:** the data ends 29 Jun 2026 (v2) / 27 Sep 2026 (v3); a check made "now" sees a long gap since the
   user's last payment. Use `timestamp` in `/api/precheck` to replay inside the data period.
5. **Edge importance needs torch**, which is not installed on every laptop (`/api/health` -> `graph_importance_error`).
6. **Latency report is from 27 Oct**; it predates the indexed graph evidence and `/api/precheck`. Re-run pending.
7. **Parser leftovers:** "postpaid" read as a debit, "Rs 10 lakh" read as Rs 10, some urgency wording missed;
   the holdout set was not fully blind. Parser `txn_type` decides pre/post-payment advice.
8. **Text model is amount-sensitive** (+-5% amount changes its band on 10.8% of flagged checks); v3 text-only
   PR-AUC is 0.629.
9. **Payee reputation** is shown as a warning but is not a model feature yet.
10. **shap 0.52 pitfall:** `TreeExplainer.expected_value` is 0 until `shap_values()` is called once. The API is
    correct; new code must read it after the call.

---

## 8. What each person does next

| Weeks | Aditi (backend / frontend / latency) | Ritesh (ML / features / storage) | Pareekshit (graph) |
|---|---|---|---|
| 9-11 | re-run Experiment G on the merged code incl. precheck and edge importance; switch the demo to v3 once agreed | real MongoDB + Redis run; precheck Medium band with an alert budget; parser-feature parity for the text model | `graph_score()` hook and fusion into `/api/precheck`; Experiment E (precision@k for the review queue); 30-SMS blind parser set |
| 12-16 | Locust test at 10 / 50 / 100 users on `/api/precheck`; start the Android app | retraining loop (Phase 9, Experiment H): `ml/retrain.py`, shadow mode, drift monitoring | graph-explanation quality on all v3 scenarios; GraphSAGE tuning on v3; paper figures |
| 17-19 | Android app: `upi://` links, QR scan, collect-request warning, calls `/api/precheck`, fails open | final re-runs of all experiments with 3-5 seeds on v3 | graph sections of the paper; demo graphs |
| 20-24 | paper (system, latency, explainability) | paper (data, models, results), merges all sections | paper (graph, GNN) |

**Decisions the team still owes:** v2 or v3 for the demo and paper (v3 recommended), and the Android approach
(Kotlin or React Native / Expo).
