# Experiment G - latency

Script: `ml/evaluation/latency_test.py`. Target from the guide: **p95 < 200 ms** per check.
Run on 10 Dec 2026, config `config_v3.yaml` (the backend default; v3 is the demo / paper dataset).

Machine: Intel64 Family 6 Model 140 Stepping 1, GenuineIntel, 4 logical CPUs, Windows 11,
Python 3.12.10, xgboost 3.4.1, shap 0.54.1, torch 2.15.0+cpu.
Storage: memory (data is lost on restart); feature store: fakeredis (in-memory, lost on restart) (history of 30000 payments
loaded in 19.6 s). Neither real MongoDB nor real Redis was available on this machine (no Docker); a real server
adds one network round trip per feature read, feature write and storage write.
GraphSAGE edge importance: available, measured on and off.
Live GraphSAGE score (fused into precheck and analyze-txn): on; preparing the
graph embeddings of the 7 replayed days (the last 7 test days, see the script) took 1.5 s once (per day:
0.267, 0.23, 0.248, 0.223, 0.259 s ...). Pre-payment checks are sent without a timestamp, i.e.
"now", as the Android app sends them; today's graph is prepared at start-up, so they never wait for it.

All times in ms, written as **p50 / p95 / p99**.

## 1. Where the time goes (in-process, one request at a time, 300 requests per path)
Precheck "features" = Redis feature-store read before the payment and write after it, plus the payment features;
"graph score + fusion" = live GraphSAGE score + weighted fusion + calibration (precheck: XGBoost calibration
when the check falls back to XGBoost alone). Full-context "features" is a lookup in the offline feature
table (a replayed test transaction), so only the precheck path shows the cost of live features.

| stage | text_only | precheck | full_context (importance off) | full_context (importance on) |
|---|---|---|---|---|
| parse | 0.1 / 0.2 / 0.2 | - | 0.1 / 0.2 / 0.2 | 0.1 / 0.2 / 0.4 |
| features | 0.6 / 0.8 / 1.1 | 1.1 / 1.9 / 2.2 | 1.2 / 2.2 / 3.3 | 1.5 / 3.0 / 4.0 |
| xgboost | 0.7 / 1.3 / 1.5 | 0.8 / 1.3 / 1.6 | 1.0 / 2.3 / 4.6 | 1.2 / 2.0 / 2.8 |
| graph score + fusion | - | 0.5 / 0.7 / 1.0 | 0.5 / 0.8 / 1.5 | 0.5 / 1.0 / 1.8 |
| shap | 1.3 / 2.2 / 2.9 | 1.6 / 2.6 / 3.3 | 2.5 / 5.6 / 58.0 | 3.1 / 5.3 / 6.7 |
| category+advice | 1.4 / 2.2 / 2.9 | 0.0 / 2.4 / 3.1 | 0.0 / 2.6 / 5.4 | 0.0 / 3.1 / 4.7 |
| graph evidence | - | - | 0.3 / 1.6 / 2.2 | 38.8 / 149.1 / 350.0 |
| storage | 1.7 / 3.0 / 3.9 | 3.4 / 5.0 / 5.9 | 5.1 / 8.0 / 9.5 | 7.0 / 12.0 / 27.6 |
| **sum of stages** | **6.0 / 7.7 / 9.4** | **8.5 / 11.1 / 14.8** | **12.2 / 19.7 / 74.8** | **51.9 / 191.6 / 373.4** |
| checks fused with GraphSAGE | - | 299/300 | 288/300 | 300/300 |

## 2. End to end through the API (in-process TestClient, no network, 300 requests per path)
"client" includes FastAPI routing and JSON encoding; "API latency_ms" is the time the route measures itself.
"fused" = checks whose answer used the GraphSAGE score (the rest fell back to XGBoost alone).

| path | client p50 / p95 / p99 ms | API latency_ms p50 / p95 / p99 | fused with GraphSAGE | p95 < 200 |
|---|---|---|---|---|
| POST /api/analyze-sms | 15.4 / 20.9 / 31.0 | 6.4 / 9.6 / 12.7 | 0/300 | yes |
| POST /api/precheck | 17.8 / 24.0 / 34.9 | 7.7 / 11.2 / 18.7 | 296/300 | yes |
| GET /api/analyze-txn (importance off) | 19.5 / 33.5 / 128.0 | 8.7 / 15.1 / 106.1 | 287/300 | yes |
| GET /api/analyze-txn (importance on) | 54.9 / 81.4 / 97.4 | 41.3 / 66.6 / 77.1 | 300/300 | yes |

## 3. Load test over HTTP (15 s per level; a third each of analyze-sms, analyze-txn, precheck)
Client-side latency (includes HTTP and waiting in the queue). "server p95" is the `latency_ms` the API reports,
which does not include queueing. "fused" = share of precheck and txn answers that used the GraphSAGE
score. "> 1.5 s" is the share of checks the Android app would give up on (fail open).
The load generator runs on the same 4-CPU machine as the server and takes CPU from it, so these
numbers are pessimistic. Each uvicorn worker keeps its own in-memory feature store.

### 3a. Fixed arrival rate (the capacity question)
| importance | workers | offered req/s | requests | errors | p50 ms | p95 ms | p99 ms | p95 precheck ms | p95 sms ms | p95 txn ms | server p95 ms | > 1.5 s | fused | p95 < 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| on | 1 | 10 | 164 | 0 | 41 | 111 | 131 | 68 | 51 | 124 | 84 | 0.0% | 100% | yes |
| on | 1 | 20 | 288 | 0 | 75 | 325 | 418 | 151 | 122 | 398 | 262 | 0.0% | 98% | no |
| on | 1 | 30 | 432 | 0 | 669 | 2191 | 2680 | 1374 | 1303 | 2614 | 1514 | 14.1% | 66% | no |
| on | 4 | 20 | 288 | 2 | 60 | 429 | 1112 | 161 | 139 | 994 | 352 | 0.3% | 100% | no |
| on | 4 | 40 | 576 | 0 | 45 | 155 | 246 | 92 | 76 | 196 | 120 | 0.2% | 100% | yes |
| on | 4 | 60 | 896 | 0 | 940 | 3656 | 5724 | 3425 | 3440 | 3960 | 284 | 31.9% | 100% | no |
| off | 1 | 10 | 164 | 0 | 40 | 69 | 79 | 71 | 57 | 69 | 34 | 0.0% | 100% | yes |
| off | 1 | 20 | 288 | 0 | 55 | 186 | 242 | 210 | 119 | 164 | 73 | 0.0% | 98% | yes |
| off | 1 | 30 | 432 | 0 | 74 | 185 | 266 | 195 | 174 | 188 | 95 | 0.0% | 98% | yes |
| off | 4 | 20 | 288 | 0 | 27 | 45 | 70 | 43 | 43 | 50 | 20 | 0.0% | 100% | yes |
| off | 4 | 40 | 576 | 0 | 36 | 71 | 94 | 74 | 68 | 71 | 25 | 0.0% | 100% | yes |
| off | 4 | 60 | 896 | 0 | 44 | 120 | 198 | 120 | 107 | 124 | 25 | 0.0% | 100% | yes |

### 3b. Concurrent users with no pause (stress test)
With no pause, latency grows with users / throughput (Little's law), so this shows the saturation point, not
normal use. A realistic Locust test with think time is in `docs/results_load.md`.

| importance | workers | users | requests | req/s | errors | p50 ms | p95 ms | p99 ms | p95 precheck ms | p95 sms ms | p95 txn ms | server p95 ms | > 1.5 s | fused | p95 < 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| on | 1 | 1 | 416 | 28.1 | 0 | 21 | 80 | 203 | 29 | 28 | 113 | 67 | 0.0% | 99% | yes |
| on | 1 | 10 | 556 | 36.7 | 0 | 142 | 727 | 879 | 189 | 169 | 847 | 669 | 0.0% | 95% | no |
| on | 1 | 50 | 477 | 30.4 | 0 | 1227 | 4496 | 6814 | 4304 | 3575 | 5811 | 1285 | 36.7% | 73% | no |
| on | 1 | 100 | 481 | 26.4 | 0 | 3198 | 8246 | 11412 | 7077 | 8296 | 8785 | 1162 | 70.7% | 75% | no |
| on | 4 | 1 | 377 | 25.5 | 0 | 25 | 92 | 108 | 29 | 28 | 102 | 74 | 0.0% | 100% | yes |
| on | 4 | 10 | 671 | 44.4 | 0 | 92 | 1011 | 1416 | 176 | 157 | 1256 | 957 | 1.0% | 98% | no |
| on | 4 | 50 | 502 | 31.9 | 0 | 950 | 4609 | 8945 | 5712 | 3879 | 4213 | 321 | 32.1% | 99% | no |
| on | 4 | 100 | 493 | 28.7 | 0 | 2822 | 7462 | 12071 | 6792 | 7147 | 8634 | 493 | 74.8% | 100% | no |
| off | 1 | 1 | 711 | 48.2 | 0 | 19 | 28 | 73 | 28 | 25 | 29 | 12 | 0.0% | 99% | yes |
| off | 1 | 10 | 876 | 58.7 | 0 | 163 | 243 | 325 | 266 | 217 | 258 | 123 | 0.0% | 95% | no |
| off | 1 | 50 | 628 | 38.7 | 0 | 1037 | 3170 | 4281 | 3288 | 3171 | 2911 | 279 | 26.4% | 79% | no |
| off | 1 | 100 | 614 | 36.6 | 0 | 1919 | 6959 | 10750 | 6246 | 6939 | 7130 | 782 | 66.6% | 85% | no |
| off | 4 | 1 | 441 | 30.2 | 0 | 27 | 48 | 164 | 50 | 47 | 48 | 23 | 0.0% | 97% | yes |
| off | 4 | 10 | 821 | 55.4 | 0 | 113 | 531 | 909 | 525 | 564 | 507 | 52 | 0.0% | 96% | no |
| off | 4 | 50 | 565 | 8.2 | 1 | 881 | 4064 | 6008 | 4245 | 4358 | 3841 | 120 | 30.1% | 97% | no |
| off | 4 | 100 | 741 | 45.9 | 0 | 1500 | 5816 | 8337 | 5445 | 5355 | 6718 | 62 | 49.9% | 100% | no |

## 4. Earlier runs on the same machine
- **10 Dec 2026, before the live GraphSAGE fusion was merged:** stage-sum p95 9.2 / 12.0 / 16.1 ms (text /
  precheck / full context); graph evidence with edge importance p95 263 ms; one HTTP user p95 32 ms.
- **27 Oct 2026 (v2, before indexed graph evidence and before /api/precheck):** stage sum p95 14.7 ms text-only,
  36.7 ms full context; graph evidence ~15 ms; one user over HTTP p95 39 ms.
- **Before the array fix (27 Oct 2026, `--quick`, 1 worker):** the models were called with a 1-row pandas
  DataFrame and `n_jobs=-1`: stage sum 31.2 / 98.7 ms (text / full); one user over HTTP p95 117 ms. Passing a
  float32 array and `n_jobs=1` (`ml_service.as_array`, `category_service`) gives bit-identical scores and SHAP
  values on the whole test period.

## 5. Findings (read from the tables above; code with the live GraphSAGE fusion, 10 Dec 2026)
- **One check at a time, every path meets the target, with the GraphSAGE fusion included.** Sum of stages p95:
  text-only 7.7 ms, **precheck 11.1 ms**, full context 19.7 ms (edge importance off). The API's own `latency_ms`
  p95: 9.6 / 11.2 / 15.1 ms. Over HTTP with one user and importance off: p95 28 ms.
- **The fusion is cheap:** live GraphSAGE score + fusion + calibration costs 0.7 ms at p95 on the precheck path and
  was used on 299 of 300 checks (one fell back to XGBoost alone).
- **Edge importance is still the expensive step:** graph evidence p95 149 ms / p99 350 ms with it on, 1.6 ms off.
  Full-context sum of stages p95 192 ms (on) vs 19.7 ms (off). It runs in the same process, so under load it slows
  the precheck requests served next to it.
- **Capacity, fixed arrival rate, importance off:** one worker meets p95 < 200 ms at 10, 20 and 30 checks/s (p95 69,
  186, 185 ms); four workers at 20, 40 and 60 checks/s (p95 45, 71, 120 ms). With importance on, one worker only at
  10 checks/s (p95 111 ms) and four workers up to 40 checks/s (p95 155 ms).
- **Under overload the fusion degrades gracefully:** when the CPU is saturated the graph score exceeds its 50 ms
  budget and the check falls back to XGBoost alone (fused share 66-85% in the overloaded rows) rather than getting
  slower.
- **Replays (dashboard) only fuse for recent days:** the live scorer caches the graph of the last 8 days
  (`ml/graph/live_score.py`, `keep=8`); in a separate check, 65 of 100 replays spread over the 30 test days fell back
  to XGBoost alone even after their days were prepared. This test therefore replays the last 7 test days. Live
  phone checks ("now") are not affected (296-299 of 300 fused).
- 4-worker results on a 4-CPU laptop that also runs the load generator are noisy (e.g. 4 workers, 50 users, no
  pause: 8.2 req/s); use them for the trend only.
- **Recommendation:** keep `GRAPH_IMPORTANCE=0` for the demo server or compute edge importance only when the graph
  view asks for it; run at least 2-4 workers for more than ~30 checks/s.
