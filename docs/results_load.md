# Load test with Locust (10 / 50 / 100 users)

Script: `ml/evaluation/load_test.py` (runs `ml/evaluation/locustfile.py`). Run on 10 Dec 2026,
config `config_v3.yaml` (backend default), 3 min per level after all users have started.
Machine: Intel64 Family 6 Model 140 Stepping 1, GenuineIntel, 4 logical CPUs, Windows 11,
Python 3.12.10. Backend: uvicorn on the same laptop, `STORAGE=memory`, in-memory feature store
(fakeredis), a fresh server per level. Locust runs on the same machine and takes CPU from the server.

**Workload.** Each user is one phone: it waits 1-2 s, then sends a check. 80% are `POST /api/precheck` for a real
test-period v3 payment (known payer and payee, its amount, app and device) sent as a payment link, QR code or collect
request; 20% are `POST /api/analyze-sms` with a test-period SMS. So 10 / 50 / 100 users offer about 7 / 33 / 67
checks per second - far more than one phone user would ever send, which is the point of the test.

All times in ms, measured by Locust at the client (they include HTTP and queueing). "fail-open" is the share of
checks that took longer than the Android app's 1.5 s timeout or failed, i.e. where the app would show
"Couldn't verify this payment" and let the user continue.

| workers | users | requests | req/s | errors | p50 | p95 | p99 | max | precheck p95 | sms p95 | fail-open (> 1.5 s or error) | p95 < 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 1182 | 6.6 | 0.00% | 19 | 35 | 66 | 556 | 35 | 33 | 0.00% | yes |
| 1 | 50 | 5414 | 31.0 | 0.00% | 61 | 390 | 720 | 1093 | 380 | 410 | 0.00% | no |
| 1 | 100 | 5566 | 32.7 | 0.00% | 980 | 5200 | 8000 | 11476 | 5600 | 3400 | 38.29% | no |
| 4 | 10 | 1147 | 6.4 | 0.00% | 26 | 88 | 480 | 1881 | 93 | 88 | 0.17% | yes |
| 4 | 50 | 3534 | 20.2 | 0.00% | 23 | 61 | 290 | 1197 | 60 | 66 | 0.00% | yes |
| 4 | 100 | 10740 | 63.3 | 0.00% | 41 | 200 | 610 | 1916 | 200 | 210 | 0.15% | no |

![Load test](images/load_test.png)

Raw Locust summaries: `docs/load_runs/*.json`.
Real MongoDB / Redis: not run - Docker is not installed on this laptop, so the comparison at 50 users on real servers is still open.

## Findings (10 Dec 2026)
- **10 phone users (about 7 checks/s): well inside the target.** One worker: p95 35 ms, p99 66 ms, 0 errors,
  no check near the 1.5 s fail-open limit.
- **50 users (about 33 checks/s) is the limit of one worker on this laptop.** It kept up (31.0 checks/s, no errors,
  no fail-open) but p95 rose to 390 ms, above the 200 ms target.
- **100 users saturates one worker.** Throughput stayed at 32.7 checks/s, the queue grew, p95 reached 5.2 s and
  38.3% of checks would have hit the app's 1.5 s fail-open (the payment still goes ahead with a warning).
- **4 workers raised capacity, but the numbers vary from run to run on a 4-CPU laptop.** At 100 users, 4 workers
  served 63.3 checks/s with p95 200 ms and 0.15% fail-open. The 50-user level was run twice: the first run
  (`docs/load_runs/w4_u50_first_run.json`) gave 16.5 checks/s, p95 120 ms, p99 2.7 s and 0.31% errors; the
  re-run (in the table) gave 20.2 checks/s, p95 61 ms and no errors. In both, Locust sent fewer checks than the
  50 users should, which points to the load generator itself running short of CPU next to four server processes.
  The 4-worker rows show the trend, not a capacity figure.
- Errors were 0 in every 1-worker run; the only errors (9 requests, first 4-worker 50-user run) were not kept by
  Locust's summary, so their status code is unknown.
- All of this was with GraphSAGE edge importance **on** (the backend default); the precheck and SMS paths do not
  use it, and no full-context replays were in this workload. With replays in the mix, `docs/results_latency.md`
  shows that importance slows the other requests too.
