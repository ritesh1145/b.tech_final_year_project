# Experiment G - latency

Script: `ml/evaluation/latency_test.py`. Target from the guide: **p95 < 200 ms** per check.

> **Measured on 27 Oct 2026, before two later changes; a re-run is pending.**
> (1) Graph evidence is now indexed (Pareekshit, 27 Oct): the graph stage below (~15 ms) is now ~0.5-1 ms,
> see `docs/results_graph_speed.md`. With torch installed, edge importance adds ~37 ms mean / ~79 ms p95.
> (2) `POST /api/precheck` was added (Ritesh, 1 Nov): server p95 7-12 ms, see `docs/results_precheck_check.md`.
> It is not part of this load test yet.

Machine: Intel64 Family 6 Model 140 Stepping 1, GenuineIntel, 4 logical CPUs, Windows 11,
Python 3.12.10, xgboost 3.4.1, shap 0.52.0.
Storage: memory (data is lost on restart) (MongoDB was not available on this machine; a real MongoDB adds a network
round trip per write). GraphSAGE edge importance in graph evidence: off (torch not installed).

## 1. Where the time goes (one request at a time, 300 requests per mode)
| stage | text_only mean ms | text_only p95 ms | full_context mean ms | full_context p95 ms |
|---|---|---|---|---|
| parse | 0.12 | 0.20 | 0.14 | 0.20 |
| features | 1.06 | 2.23 | 2.29 | 3.88 |
| xgboost | 3.33 | 6.00 | 5.18 | 7.67 |
| shap | 2.18 | 4.55 | 2.41 | 4.14 |
| category+advice | 0.50 | 3.01 | 0.22 | 1.92 |
| graph evidence | - | - | 15.04 | 17.93 |
| storage | 2.91 | 5.43 | 4.79 | 7.28 |

Sum of the stages per request - text-only: mean 10.1 ms, p95 14.7 ms; full-context: mean 30.1 ms, p95 36.7 ms.

**Before the fix (same machine, 27 Oct 2026, `--quick`, 1 worker).** The models were called with a 1-row pandas
DataFrame and `n_jobs=-1`: XGBoost 7.7 / 14.6 ms, SHAP 11.4 / 19.1 ms, graph evidence 42.6 ms (text / full);
stage sum 31.2 / 98.7 ms; one user over HTTP p95 117 ms at 12.5 req/s. Passing a float32 array and
`n_jobs=1` (`ml_service.as_array`, `category_service`) gives bit-identical scores and SHAP values on the whole
test period and cuts single-check p95 to the numbers above.

## 2. Load test over HTTP (15 s per level, half analyze-sms, half analyze-txn)
Client-side latency (includes HTTP and waiting in the queue). "server p95" is the `latency_ms` the API itself
reports, which does not include queueing. The load generator runs on the same 4-CPU machine as the
server and takes CPU from it, so these numbers are pessimistic.

### 2a. Fixed arrival rate (the capacity question)
Checks arrive at random at a fixed rate, as they would from many phones.

| workers | offered req/s | requests | errors | p50 ms | p95 ms | p99 ms | server p95 ms | p95 < 200 |
|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 164 | 0 | 50 | 106 | 124 | 64 | yes |
| 1 | 20 | 288 | 0 | 85 | 321 | 529 | 240 | no |
| 1 | 30 | 432 | 0 | 1444 | 4954 | 5719 | 806 | no |
| 1 | 40 | 576 | 0 | 3604 | 11907 | 12426 | 817 | no |
| 4 | 20 | 288 | 0 | 51 | 113 | 193 | 69 | yes |
| 4 | 40 | 576 | 0 | 50 | 122 | 167 | 71 | yes |
| 4 | 60 | 896 | 0 | 360 | 2339 | 3785 | 71 | no |
| 4 | 80 | 1216 | 0 | 831 | 3067 | 4998 | 64 | no |

### 2b. Concurrent users with no pause (stress test)
Each user sends the next check the moment the previous answer arrives. With no pause, latency grows with
users / throughput (Little's law), so this shows the saturation point, not normal use.

| workers | users | requests | req/s | errors | p50 ms | p95 ms | p99 ms | p95 sms ms | p95 txn ms | server p95 ms | p95 < 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 564 | 38.3 | 0 | 28 | 39 | 44 | 20 | 41 | 28 | yes |
| 1 | 10 | 665 | 44.4 | 0 | 173 | 468 | 583 | 226 | 538 | 381 | no |
| 1 | 50 | 454 | 29.7 | 0 | 1547 | 3553 | 5823 | 3729 | 3400 | 900 | no |
| 1 | 100 | 467 | 27.6 | 0 | 2593 | 9002 | 12557 | 9693 | 8722 | 945 | no |
| 4 | 1 | 498 | 33.8 | 0 | 30 | 52 | 99 | 27 | 65 | 36 | yes |
| 4 | 10 | 1043 | 70.4 | 0 | 119 | 283 | 456 | 262 | 306 | 102 | no |
| 4 | 50 | 720 | 46.2 | 1 | 707 | 3252 | 4880 | 3341 | 2990 | 77 | no |
| 4 | 100 | 396 | 20.1 | 0 | 2768 | 11915 | 15445 | 11702 | 11956 | 444 | no |
