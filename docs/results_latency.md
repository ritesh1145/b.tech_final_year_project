# Experiment G - latency

Script: `ml/evaluation/latency_test.py`. Target from the guide: **p95 < 200 ms** per check.
Run on 10 Dec 2026, config `config_v3.yaml` (the backend default; v3 is the demo / paper dataset).

Machine: Intel64 Family 6 Model 140 Stepping 1, GenuineIntel, 4 logical CPUs, Windows 11,
Python 3.12.10, xgboost 3.4.1, shap 0.54.1, torch 2.15.0+cpu.
Storage: memory (data is lost on restart); feature store: fakeredis (in-memory, lost on restart) (history of 30000 payments
loaded in 21.9 s). Neither real MongoDB nor real Redis was available on this machine (no Docker); a real server
adds one network round trip per feature read, feature write and storage write.
GraphSAGE edge importance: available, measured on and off.

All times in ms, written as **p50 / p95 / p99**.

## 1. Where the time goes (in-process, one request at a time, 300 requests per path)
Precheck "features" = Redis feature-store read before the payment and write after it, plus the payment features;
precheck "xgboost" includes the isotonic calibration. Full-context "features" is a lookup in the offline feature
table (a replayed test transaction), so only the precheck path shows the cost of live features.

| stage | text_only | precheck | full_context (importance off) | full_context (importance on) |
|---|---|---|---|---|
| parse | 0.1 / 0.1 / 0.3 | - | 0.1 / 0.2 / 0.3 | 0.1 / 0.2 / 0.4 |
| features | 0.6 / 1.1 / 1.6 | 1.2 / 2.1 / 2.7 | 1.3 / 2.5 / 3.3 | 1.4 / 2.6 / 3.3 |
| xgboost | 0.8 / 1.7 / 1.9 | 1.1 / 2.0 / 2.4 | 1.0 / 1.8 / 2.2 | 1.1 / 1.9 / 2.3 |
| shap | 1.4 / 2.7 / 3.5 | 1.7 / 3.2 / 3.8 | 2.6 / 4.2 / 4.9 | 2.9 / 4.6 / 5.2 |
| category+advice | 1.5 / 2.7 / 3.3 | 1.5 / 2.8 / 3.9 | 0.0 / 2.8 / 4.2 | 0.0 / 3.1 / 3.5 |
| graph evidence | - | - | 0.3 / 1.7 / 2.6 | 37.3 / 262.9 / 306.7 |
| storage | 2.0 / 3.6 / 4.6 | 3.6 / 5.8 / 6.9 | 5.5 / 8.1 / 9.5 | 7.0 / 10.8 / 13.8 |
| **sum of stages** | **6.6 / 9.2 / 10.0** | **9.6 / 12.0 / 13.7** | **12.4 / 16.1 / 19.1** | **51.3 / 274.6 / 317.7** |

## 2. End to end through the API (in-process TestClient, no network, 300 requests per path)
"client" includes FastAPI routing and JSON encoding; "API latency_ms" is the time the route measures itself.

| path | client p50 / p95 / p99 ms | API latency_ms p50 / p95 / p99 | p95 < 200 |
|---|---|---|---|
| POST /api/analyze-sms | 17.9 / 20.4 / 22.5 | 7.3 / 9.4 / 10.7 | yes |
| POST /api/precheck | 19.6 / 23.6 / 30.0 | 8.1 / 10.7 / 12.5 | yes |
| GET /api/analyze-txn (importance off) | 23.8 / 36.5 / 46.1 | 10.5 / 15.8 / 18.7 | yes |
| GET /api/analyze-txn (importance on) | 60.6 / 93.4 / 123.3 | 46.4 / 77.1 / 97.2 | yes |

## 3. Load test over HTTP (15 s per level; a third each of analyze-sms, analyze-txn, precheck)
Client-side latency (includes HTTP and waiting in the queue). "server p95" is the `latency_ms` the API reports,
which does not include queueing. "> 1.5 s" is the share of checks the Android app would give up on (fail open).
The load generator runs on the same 4-CPU machine as the server and takes CPU from it, so these
numbers are pessimistic. Each uvicorn worker keeps its own in-memory feature store.

### 3a. Fixed arrival rate (the capacity question)
| importance | workers | offered req/s | requests | errors | p50 ms | p95 ms | p99 ms | p95 precheck ms | p95 sms ms | p95 txn ms | server p95 ms | > 1.5 s | p95 < 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| on | 1 | 10 | 164 | 0 | 164 | 773 | 1057 | 290 | 215 | 936 | 652 | 0.0% | no |
| on | 1 | 20 | 288 | 0 | 4965 | 12292 | 14170 | 13730 | 10866 | 12329 | 5104 | 93.4% | no |
| on | 1 | 30 | 432 | 1 | 5922 | 14597 | 20605 | 15238 | 14039 | 14681 | 2499 | 93.0% | no |
| on | 4 | 20 | 288 | 0 | 2347 | 8593 | 11123 | 5822 | 7021 | 10169 | 2701 | 66.7% | no |
| on | 4 | 40 | 576 | 0 | 3252 | 13128 | 20719 | 13529 | 12752 | 12713 | 1345 | 79.5% | no |
| on | 4 | 60 | 896 | 0 | 2505 | 9400 | 13247 | 9892 | 8911 | 9475 | 431 | 73.3% | no |
| off | 1 | 10 | 164 | 0 | 47 | 87 | 103 | 85 | 78 | 90 | 37 | 0.0% | yes |
| off | 1 | 20 | 288 | 0 | 74 | 244 | 321 | 259 | 230 | 206 | 103 | 0.0% | no |
| off | 1 | 30 | 432 | 0 | 130 | 491 | 549 | 484 | 499 | 492 | 168 | 0.0% | no |
| off | 4 | 20 | 288 | 2 | 683 | 2920 | 3953 | 2723 | 3176 | 2529 | 58 | 19.6% | no |
| off | 4 | 40 | 576 | 0 | 42 | 75 | 108 | 76 | 72 | 79 | 27 | 0.0% | yes |
| off | 4 | 60 | 896 | 0 | 594 | 1895 | 2768 | 1900 | 1911 | 1850 | 17 | 10.6% | no |

### 3b. Concurrent users with no pause (stress test)
With no pause, latency grows with users / throughput (Little's law), so this shows the saturation point, not
normal use. A realistic Locust test with think time is in `docs/results_load.md`.

| importance | workers | users | requests | req/s | errors | p50 ms | p95 ms | p99 ms | p95 precheck ms | p95 sms ms | p95 txn ms | server p95 ms | > 1.5 s | p95 < 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| on | 1 | 1 | 253 | 17.1 | 0 | 20 | 302 | 420 | 28 | 27 | 370 | 292 | 0.0% | no |
| on | 1 | 10 | 549 | 38.3 | 0 | 140 | 752 | 958 | 197 | 226 | 911 | 696 | 0.0% | no |
| on | 1 | 50 | 461 | 28.2 | 0 | 1250 | 4717 | 7065 | 4780 | 3948 | 5533 | 411 | 37.7% | no |
| on | 1 | 100 | 407 | 18.5 | 0 | 3565 | 11827 | 16175 | 12400 | 10154 | 12792 | 1120 | 86.2% | no |
| on | 4 | 1 | 48 | 3.3 | 0 | 44 | 1414 | 1888 | 60 | 68 | 1787 | 1395 | 6.2% | no |
| on | 4 | 10 | 155 | 10.4 | 0 | 112 | 3980 | 10082 | 285 | 407 | 9983 | 3898 | 20.0% | no |
| on | 4 | 50 | 231 | 13.4 | 0 | 2471 | 8527 | 10843 | 5092 | 5104 | 10579 | 6548 | 69.7% | no |
| on | 4 | 100 | 324 | 14.5 | 0 | 5129 | 12874 | 15656 | 12197 | 11110 | 15218 | 3765 | 89.8% | no |
| off | 1 | 1 | 594 | 40.5 | 0 | 24 | 32 | 40 | 30 | 28 | 36 | 16 | 0.0% | yes |
| off | 1 | 10 | 783 | 52.5 | 0 | 177 | 302 | 397 | 290 | 311 | 290 | 146 | 0.0% | no |
| off | 1 | 50 | 563 | 35.4 | 0 | 1022 | 3852 | 6020 | 4051 | 3326 | 3800 | 145 | 32.9% | no |
| off | 1 | 100 | 517 | 29.6 | 0 | 2590 | 7495 | 12234 | 7525 | 7178 | 7483 | 264 | 73.9% | no |
| off | 4 | 1 | 637 | 43.2 | 0 | 23 | 29 | 37 | 27 | 27 | 31 | 14 | 0.0% | yes |
| off | 4 | 10 | 882 | 59.4 | 0 | 97 | 497 | 867 | 480 | 533 | 418 | 24 | 0.0% | no |
| off | 4 | 50 | 509 | 28.1 | 0 | 1048 | 5439 | 7588 | 5027 | 5529 | 5908 | 88 | 34.6% | no |
| off | 4 | 100 | 260 | 13.6 | 0 | 5390 | 13721 | 14225 | 13492 | 13941 | 13591 | 610 | 93.5% | no |

## 4. Earlier runs on the same machine
- **27 Oct 2026 (v2, before indexed graph evidence and before /api/precheck):** stage sum p95 14.7 ms text-only,
  36.7 ms full context; graph evidence ~15 ms; one user over HTTP p95 39 ms.
- **Before the array fix (27 Oct 2026, `--quick`, 1 worker):** the models were called with a 1-row pandas
  DataFrame and `n_jobs=-1`: stage sum 31.2 / 98.7 ms (text / full); one user over HTTP p95 117 ms. Passing a
  float32 array and `n_jobs=1` (`ml_service.as_array`, `category_service`) gives bit-identical scores and SHAP
  values on the whole test period.

## 5. Findings (read from the tables above, 10 Dec 2026)
- **One check at a time, every path meets the target.** Sum of stages p95: text-only 9.2 ms, precheck 12.0 ms,
  full context 16.1 ms (importance off). Through FastAPI in-process the API's own `latency_ms` p95 is 9.4 /
  10.7 / 15.8 ms; over HTTP with one user and importance off, p95 is 32 ms (1 worker).
- **The pre-payment check is cheap:** the live feature store (read + write on fakeredis) costs 2.1 ms at p95; the
  largest precheck stage is the storage write (5.8 ms p95).
- **GraphSAGE edge importance dominates the full-context path on v3.** Graph evidence goes from 1.7 ms p95 (off) to
  263 ms p95 / 307 ms p99 (on) in section 1, and 77 ms p95 in section 2 on the same 300 transactions (second pass).
  The 37 ms mean / 79 ms p95 noted earlier (`docs/results_graph_speed.md`) does not hold on v3 with the
  10 Dec GraphSAGE model. Over HTTP with importance on, even one user misses the target (p95 302 ms, txn
  requests 370 ms), and because the work is CPU-bound in the same process it also slows the precheck requests
  served next to it (10 req/s: precheck p95 290 ms with importance on vs 85 ms with it off).
- **Capacity of one laptop worker (importance off):** 10 checks/s arriving at random -> p95 87 ms; 20 checks/s ->
  p95 244 ms (just over the target); 30 checks/s -> p95 491 ms. No check took over 1.5 s at these rates.
- **4 workers did not help on this 4-CPU laptop.** The 4-worker rows are erratic (e.g. 20 req/s worse than
  40 req/s): four workers, each with its own models and feature store, compete with the load generator and with
  other programs (a separate dev server was also running) for 4 CPUs. Treat them as noise, not as a capacity
  figure; a real multi-core server and a real Redis shared by the workers are needed for that.
- **Recommendation (not changed here, scoring code belongs to Pareekshit):** keep `GRAPH_IMPORTANCE=0` for the
  demo server, or compute edge importance only when the graph view asks for it, so it never sits on the
  pre-payment path.
