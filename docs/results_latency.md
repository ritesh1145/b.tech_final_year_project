# Experiment G - latency

Script: `ml/evaluation/latency_test.py`. Target from the guide: **p95 < 200 ms** per check.
Run on 11 Dec 2026, config `config_v3.yaml` (the backend default; v3 is the demo / paper dataset).

Machine: Intel64 Family 6 Model 140 Stepping 1, GenuineIntel, 4 logical CPUs, Windows 11,
Python 3.12.10, xgboost 3.4.1, shap 0.54.1, torch 2.15.0+cpu.
Storage: memory (data is lost on restart); feature store: fakeredis (in-memory, lost on restart) (history of 30000 payments
loaded in 21.9 s). Neither real MongoDB nor real Redis was available on this machine (no Docker); a real server
adds one network round trip per feature read, feature write and storage write.
GraphSAGE edge importance: available on request (GET /api/graph-importance/{id}), measured separately.
Live GraphSAGE score (fused into precheck and analyze-txn): on; preparing the
graph embeddings of the 30 replayed days (all test days; most already prepared at start-up) took 0.0 s once (per day:
0.242, 0.538, 0.254, 0.311, 0.928 s ...). Pre-payment checks are sent without a timestamp, i.e.
"now", as the Android app sends them; today's graph is prepared at start-up, so they never wait for it.

All times in ms, written as **p50 / p95 / p99**.

## 1. Where the time goes (in-process, one request at a time, 300 requests per path)
Precheck "features" = Redis feature-store read before the payment and write after it, plus the payment features;
"graph score + fusion" = live GraphSAGE score + weighted fusion + calibration (precheck: XGBoost calibration
when the check falls back to XGBoost alone). Full-context "features" is a lookup in the offline feature
table (a replayed test transaction), so only the precheck path shows the cost of live features.

| stage | text_only | precheck | full_context |
|---|---|---|---|
| parse | 0.1 / 0.2 / 0.3 | - | 0.1 / 0.2 / 0.3 |
| features | 0.6 / 0.9 / 1.2 | 1.2 / 2.0 / 2.2 | 1.2 / 2.2 / 2.8 |
| xgboost | 0.8 / 1.3 / 1.5 | 0.8 / 1.3 / 2.1 | 1.0 / 1.6 / 1.7 |
| graph score + fusion | - | 0.5 / 0.7 / 0.8 | 0.5 / 0.8 / 1.3 |
| shap | 1.3 / 2.1 / 2.4 | 1.6 / 2.7 / 3.4 | 2.5 / 4.3 / 5.1 |
| category+advice | 1.5 / 2.5 / 2.9 | 0.0 / 2.3 / 2.7 | 0.0 / 3.2 / 3.6 |
| graph evidence | - | - | 0.3 / 1.8 / 3.1 |
| storage | 1.9 / 3.6 / 4.6 | 3.3 / 7.2 / 8.5 | 5.2 / 11.5 / 13.6 |
| **sum of stages** | **5.9 / 9.8 / 12.0** | **8.7 / 15.1 / 17.6** | **12.0 / 23.4 / 26.8** |
| checks fused with GraphSAGE | - | 300/300 | 300/300 |

## 2. End to end through the API (in-process TestClient, no network, 300 requests per path)
"client" includes FastAPI routing and JSON encoding; "API latency_ms" is the time the route measures itself.
"fused" = checks whose answer used the GraphSAGE score (the rest fell back to XGBoost alone).

| path | client p50 / p95 / p99 ms | API latency_ms p50 / p95 / p99 | fused with GraphSAGE | p95 < 200 |
|---|---|---|---|---|
| POST /api/analyze-sms | 14.1 / 19.5 / 23.5 | 6.3 / 8.7 / 10.6 | 0/300 | yes |
| POST /api/precheck | 16.2 / 18.9 / 21.8 | 7.4 / 9.4 / 10.3 | 300/300 | yes |
| GET /api/analyze-txn | 19.0 / 26.1 / 31.2 | 8.8 / 12.6 / 16.5 | 300/300 | yes |
| GET /api/analyze-txn?importance=true (cached importance) | 22.7 / 30.2 / 33.7 | 9.9 / 13.6 / 15.5 | 300/300 | yes |

### Edge importance for the graph view (in-process, `graph_service.importance_for_txn`, LRU cache of
256 transactions)
| edge importance (graph view) | requests | p50 / p95 / p99 ms |
|---|---|---|
| first request for a transaction | 300 | 39.9 / 322.1 / 380.3 |
| repeated (cached) | 256 | 0.2 / 2.0 / 2.7 |

## 3. Load test over HTTP (15 s per level; a third each of analyze-sms, analyze-txn, precheck)
Client-side latency (includes HTTP and waiting in the queue). "server p95" is the `latency_ms` the API reports,
which does not include queueing. "fused" = share of precheck and txn answers that used the GraphSAGE
score. "> 1.5 s" is the share of checks the Android app would give up on (fail open).
The load generator runs on the same 4-CPU machine as the server and takes CPU from it, so these
numbers are pessimistic. Each uvicorn worker keeps its own in-memory feature store.

### 3a. Fixed arrival rate (the capacity question)
| workers | offered req/s | requests | errors | p50 ms | p95 ms | p99 ms | p95 precheck ms | p95 sms ms | p95 txn ms | server p95 ms | > 1.5 s | fused | p95 < 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 164 | 0 | 35 | 79 | 95 | 78 | 73 | 80 | 33 | 0.0% | 100% | yes |
| 1 | 20 | 288 | 0 | 50 | 142 | 209 | 140 | 135 | 158 | 72 | 0.0% | 99% | yes |
| 1 | 30 | 432 | 0 | 88 | 640 | 866 | 672 | 577 | 691 | 198 | 0.0% | 91% | no |
| 4 | 20 | 288 | 0 | 27 | 48 | 122 | 44 | 45 | 48 | 14 | 0.0% | 100% | yes |
| 4 | 40 | 576 | 0 | 33 | 99 | 204 | 96 | 103 | 94 | 22 | 0.2% | 100% | yes |
| 4 | 60 | 896 | 0 | 44 | 119 | 189 | 110 | 141 | 104 | 26 | 0.1% | 100% | yes |

### 3b. Concurrent users with no pause (stress test)
With no pause, latency grows with users / throughput (Little's law), so this shows the saturation point, not
normal use. A realistic Locust test with think time is in `docs/results_load.md`.

| workers | users | requests | req/s | errors | p50 ms | p95 ms | p99 ms | p95 precheck ms | p95 sms ms | p95 txn ms | server p95 ms | > 1.5 s | fused | p95 < 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 722 | 48.8 | 0 | 20 | 28 | 35 | 27 | 26 | 30 | 12 | 0.0% | 100% | yes |
| 1 | 10 | 846 | 56.8 | 0 | 170 | 247 | 401 | 276 | 221 | 242 | 135 | 0.0% | 91% | no |
| 1 | 50 | 561 | 35.4 | 0 | 1049 | 3784 | 4951 | 3645 | 3818 | 3679 | 154 | 33.3% | 94% | no |
| 1 | 100 | 567 | 32.7 | 0 | 2616 | 6730 | 11697 | 6154 | 7602 | 6845 | 286 | 67.9% | 86% | no |
| 4 | 1 | 901 | 60.8 | 0 | 16 | 20 | 24 | 19 | 18 | 22 | 9 | 0.0% | 100% | yes |
| 4 | 10 | 1303 | 18.3 | 3 | 69 | 292 | 544 | 284 | 300 | 293 | 21 | 0.0% | 100% | no |
| 4 | 50 | 931 | 60.3 | 0 | 584 | 2255 | 3152 | 2244 | 2064 | 2416 | 26 | 15.8% | 100% | no |
| 4 | 100 | 874 | 13.8 | 40 | 815 | 2976 | 4361 | 2977 | 3016 | 2949 | 63 | 23.7% | 100% | no |

## 4. Earlier runs on the same machine
- **10 Dec 2026, with the fusion, before edge importance moved to its own route:** stage-sum p95 7.7 / 11.1 /
  19.7 ms (text / precheck / full context without importance); graph evidence with importance inline p95 149 ms.
- **10 Dec 2026, before the live GraphSAGE fusion was merged:** stage-sum p95 9.2 / 12.0 / 16.1 ms (text /
  precheck / full context); graph evidence with edge importance p95 263 ms; one HTTP user p95 32 ms.
- **27 Oct 2026 (v2, before indexed graph evidence and before /api/precheck):** stage sum p95 14.7 ms text-only,
  36.7 ms full context; graph evidence ~15 ms; one user over HTTP p95 39 ms.
- **Before the array fix (27 Oct 2026, `--quick`, 1 worker):** the models were called with a 1-row pandas
  DataFrame and `n_jobs=-1`: stage sum 31.2 / 98.7 ms (text / full); one user over HTTP p95 117 ms. Passing a
  float32 array and `n_jobs=1` (`ml_service.as_array`, `category_service`) gives bit-identical scores and SHAP
  values on the whole test period.

## 5. Findings (11 Dec 2026, code with the live GraphSAGE fusion and edge importance on request)
- **One check at a time, every path meets the target.** Sum of stages p95: text-only 9.8 ms, **precheck 15.1 ms**,
  full context 23.4 ms. The API's own `latency_ms` p95: 8.7 / 9.4 / 12.6 ms. Over HTTP with one user: p95 28 ms
  (1 worker), 20 ms (4 workers). The precheck stage sum is higher than on 10 Dec (11.1 ms) mainly because the
  in-memory storage write was slower in this run (p95 7.2 vs 5.0 ms); the model stages are unchanged.
- **The fusion is cheap and now used everywhere:** GraphSAGE score + fusion + calibration p95 0.7 ms (precheck),
  300 of 300 prechecks and **300 of 300 replays spread over all 30 test days** fused. On 10 Dec, replays were
  limited to the last 7 days because the graph cache held only 8 days; that cache now holds the test period.
- **Edge importance is off the check path.** `/api/analyze-txn` no longer computes it (graph evidence p95 1.8 ms).
  The graph view asks for it separately: first request for a transaction p95 322 ms, repeated (cached) p95 2.0 ms.
  `/api/analyze-txn?importance=true` with the importance cached: client p95 30 ms.
- **Capacity, fixed arrival rate:** one worker meets p95 < 200 ms at 10 and 20 checks/s (p95 79, 142 ms), not at
  30 (640 ms, none over 1.5 s); four workers at 20, 40 and 60 checks/s (p95 48, 99, 119 ms).
- Under overload the graph score exceeds its 50 ms budget and the check falls back to XGBoost alone (fused share
  86-94% in the overloaded 1-worker rows) instead of getting slower.
- 4-worker no-pause rows on this 4-CPU laptop with the load generator on the same machine are noisy (e.g. 10 users:
  18.3 req/s and 3 errors; 100 users: 13.8 req/s and 40 errors, while 50 users gave 60.3 req/s and none); use them
  for the trend only. The Locust test with think time (`docs/results_load.md`) had 0 errors at every level.
