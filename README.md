# Explainable Temporal-Graph-Based UPI Fraud Detection with Real-Time Pre-Payment Risk Advisory

B.Tech final-year project - Ritesh Singh, Aditi Yadav, Pareekshit Singh.

Most UPI fraud tricks the user into approving the payment themselves: a fake collect request, a phishing SMS, a
caller pretending to be the bank. This system checks a payment **before the user enters the PIN** and:

- scores the risk from the payment, the user's own history and the network of accounts around the payee;
- explains the score in plain words (SHAP) and shows the suspicious accounts around the payee (graph evidence);
- names the fraud type (C1-C9, e.g. collect-request scam, account takeover, mule network);
- gives advice for that type and stage (before / after payment) in English and Hindi;
- stores every check and the user's feedback for review and retraining.

It only advises. It never touches money, PINs or bank systems. The data is synthetic, so the scores describe a
prototype, not a production system.

![Risk card for a replayed transaction](docs/images/demo_full_context.png)

**Full project status, results and next steps:** [`docs/project_status.md`](docs/project_status.md).

---

## Key results (test period, mean of 3 seeds)

| Model | Dataset v2 PR-AUC | Dataset v3 PR-AUC |
|---|---|---|
| XGBoost, SMS features only | 0.929 | 0.629 |
| + user history | 0.975 | 0.693 |
| + graph features (full model) | 0.993 | 0.736 |
| + GraphSAGE fusion | 0.993 | **0.754** |
| **Pre-payment check (no SMS needed)** | **0.971** | **0.696** |

- Every added information source helps: history, then the account graph, then the learned GraphSAGE embedding.
- Checking **before** paying costs only about 0.02 PR-AUC compared with waiting for the SMS.
- A pre-payment check takes about **7-12 ms** on the server (p95; target < 200 ms).
- Live features match the offline training features exactly (0 mismatches over 210,000 / 450,000 values).
- v3 (30k txns, 180 days, 2% label noise, all 9 fraud types) is deliberately harder than v2 (15k txns, 90 days).

---

## How to run (Windows)

You need **Python 3.12** and **Node.js 18+**. Run every command from the project folder unless it says otherwise.

### 1. One-time setup
```powershell
py -3.12 -m venv venv312
venv312\Scripts\python.exe -m pip install -r requirements.txt -r backend/requirements.txt httpx
cd frontend
npm install
cd ..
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

### 4. Open
| URL | What |
|---|---|
| http://localhost:5173 | dashboard |
| http://127.0.0.1:8000/docs | interactive API docs (try every endpoint) |
| http://127.0.0.1:8000/api/health | status of models, storage, feature store, graph importance |

Stop with `Ctrl+C` in each terminal.

### 5. Demo (Analyze page)
1. **Paste an SMS:** click *Example 1/2/3*, then *Analyze SMS* (text-only model).
2. **Replay a transaction:** pick one from the dropdown (full model + graph evidence).
3. **Check a payment before paying:** click *Refund collect request*, *Usual shop payment* or
   *Large payment to a stranger*, then *Check payment* (pre-payment model with live features).

Every check then shows up in *History*, Medium/High checks in *Live alerts* and the *Review queue*, and a payee's
network in *Graph view*.

### Options (set in terminal 1 before starting the backend)
| Want | PowerShell |
|---|---|
| Use dataset v3 instead of v2 | `$env:UPI_CONFIG="config_v3.yaml"` |
| Your own hashing secret for stored ids | `$env:HASH_SALT="any-long-secret"` |
| Faster start without the feature store (precheck off) | `$env:FEATURE_STORE_PRELOAD="0"` |
| Turn off GraphSAGE edge importance | `$env:GRAPH_IMPORTANCE="0"` |
| Real MongoDB and Redis (needs Docker) | `docker compose up -d` |

Without MongoDB / Redis the API automatically uses in-memory versions: everything works, but stored checks are
lost when the backend stops.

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
| `parser_eval.py` | SMS parser accuracy | `docs/results_parser.md` |
| `shap_stability.py` | SHAP explanation stability | `docs/results_shap_stability.md` |
| `ml/graph/experiment_f.py` (v3) | edge importance vs true mule rings | `docs/v3/results_gnn.md` |

---

## Project structure
```
backend/        FastAPI API (main.py), services/ (models, precheck, feature store, parser, fraud types,
                graph, storage), playbooks/ (advice EN/HI)
frontend/       React + Vite dashboard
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
| Storage, feedback, privacy | [`docs/storage.md`](docs/storage.md) |
| Dashboard | [`docs/dashboard.md`](docs/dashboard.md) |
| Graph schema | [`docs/graph_schema.md`](docs/graph_schema.md) |

## Team
| Member | Area |
|---|---|
| Ritesh Singh | baselines, features, live feature store, pre-payment check, fraud-type categoriser, storage, evaluation |
| Aditi Yadav | backend API, SHAP explanations, dashboard, SMS parser, latency |
| Pareekshit Singh | graph features, GraphSAGE, fusion, graph evidence, dataset v3 |

Contributions go through pull requests from each member's fork `main` to
[`ritesh1145/b.tech_final_year_project`](https://github.com/ritesh1145/b.tech_final_year_project).
