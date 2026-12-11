# Load test with Locust (10 / 50 / 100 users)

Script: `ml/evaluation/load_test.py` (runs `ml/evaluation/locustfile.py`). Run on 11 Dec 2026,
config `config_v3.yaml` (backend default), 3 min per level after all users have started.
Machine: Intel64 Family 6 Model 140 Stepping 1, GenuineIntel, 4 logical CPUs, Windows 11,
Python 3.12.10. Backend: uvicorn on the same laptop, `STORAGE=memory`, in-memory feature store
(fakeredis), a fresh server per level. Locust runs on the same machine and takes CPU from the server.

**Workload.** Each user is one phone: it waits 1-2 s, then sends a check. 80% are `POST /api/precheck` for a real
test-period v3 payment (known payer and payee, its amount, app and device) sent as a payment link, QR code or collect
request, without a timestamp ("now", as the Android app sends it); 20% are `POST /api/analyze-sms` with a
test-period SMS. The pre-payment check includes the live GraphSAGE score fused with XGBoost ("precheck fused" =
share of answers that used it; the rest fell back to XGBoost alone). So 10 / 50 / 100 users offer about 7 / 33 / 67
checks per second - far more than one phone user would ever send, which is the point of the test.

All times in ms, measured by Locust at the client (they include HTTP and queueing). "fail-open" is the share of
checks that took longer than the Android app's 1.5 s timeout or failed, i.e. where the app would show
"Couldn't verify this payment" and let the user continue.

| workers | users | requests | req/s | errors | p50 | p95 | p99 | max | precheck p95 | sms p95 | fail-open (> 1.5 s or error) | precheck fused | p95 < 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 1175 | 6.6 | 0.00% | 17 | 29 | 44 | 227 | 29 | 28 | 0.00% | 100% | yes |
| 1 | 50 | 5604 | 32.0 | 0.00% | 39 | 190 | 330 | 490 | 200 | 170 | 0.00% | 98% | yes |
| 1 | 100 | 6980 | 41.0 | 0.00% | 710 | 2400 | 2800 | 3441 | 2500 | 870 | 27.74% | 93% | no |
| 4 | 10 | 1177 | 6.6 | 0.00% | 15 | 22 | 31 | 58 | 22 | 21 | 0.00% | 100% | yes |
| 4 | 50 | 5733 | 32.7 | 0.00% | 17 | 33 | 47 | 149 | 33 | 32 | 0.00% | 100% | yes |
| 4 | 100 | 11069 | 65.1 | 0.00% | 25 | 71 | 110 | 663 | 72 | 68 | 0.00% | 100% | yes |

![Load test](images/load_test.png)

Raw Locust summaries: `docs/load_runs/*.json`.
Real MongoDB / Redis: not run - Docker is not installed on this laptop, so the comparison at 50 users on real servers is still open.

## Findings (11 Dec 2026, code with the live GraphSAGE fusion and edge importance on request)
- **One worker** handles 10 and 50 phone users within the target: p95 29 ms and 190 ms, 0 errors, no check over
  the app's 1.5 s fail-open limit. At 100 users it saturates at 41.0 checks/s: p95 2.4 s and 27.7% of checks would
  fail open.
- **Four workers** stay within the target at every level: p95 22 / 33 / 71 ms for 10 / 50 / 100 users, 65.1
  checks/s at 100 users, 0 errors, 0% fail-open.
- The live GraphSAGE score was fused into 93-100% of pre-payment checks; when the server is saturated it falls
  back to XGBoost alone rather than slowing the check.
- **Compared with 10 Dec (fusion, but edge importance computed inside every `/api/analyze-txn`):** one worker,
  50 users p95 690 -> 190 ms; 100 users fail-open 47.6% -> 27.7% and 31.6 -> 41.0 checks/s; four workers,
  100 users p95 97 -> 71 ms and 47.7 -> 65.1 checks/s, 0.15% -> 0% errors. Moving edge importance to its own route
  freed the CPU the checks were waiting for.
- Real MongoDB and Redis were not available (no Docker); a real server adds one network round trip per feature
  read, feature write and storage write.

## Real MongoDB and Redis (11 Dec 2026)

Run by Ritesh on the same laptop (Intel64 Family 6 Model 140, 4 logical CPUs, Windows 11, Python 3.12.10), config
`config_v3.yaml`. Servers from `docker compose up -d` (Docker Desktop 4.70, engine 29.4): MongoDB 7.0.50
(`mongo:7`) and Redis 7.4.12 (`redis:7`), both on the laptop. Backend: `STORAGE=mongo`, database `upi_fraud_load`,
`REDIS_URL=redis://localhost:6379/3`; `/api/health` showed `storage.backend: mongodb` and feature store
`redis (redis://localhost:6379/3)`, `ready`, 30,000 rows. Locust 2.48.0 run directly, as above:
`locust -f ml/evaluation/locustfile.py --host http://127.0.0.1:8000 --headless -u <users> -r 10 -t 3m --csv ...`
(not through `load_test.py`, which forces `STORAGE=memory`).

Before each level Redis db 3 was emptied and the Mongo database dropped, so every level starts like the in-memory
runs (fresh store). Because all workers share one real Redis, the history was loaded once by a single worker
(66-72 s to `ready`) and the server was then restarted with 4 workers; otherwise every worker would load the same
history into the shared store at the same time and count each payment four times.

| workers | users | requests | req/s | errors | p50 | p95 | p99 | max | precheck p95 | sms p95 | fail-open (> 1.5 s or error) | precheck fused | p95 < 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 50 | 5,796 | 32.4 | 0 | 28 | 69 | 110 | 194 | 71 | 61 | 0.0% | 4,629 / 4,629 | yes |
| 4 | 50 | 5,815 | 32.4 | 0 | 19 | 28 | 39 | 180 | 28 | 27 | 0.0% | 4,666 / 4,666 | yes |
| 4 | 100 | 11,470 | 64.0 | 0 | 25 | 43 | 57 | 210 | 44 | 39 | 0.0% | 9,144 / 9,144 | yes |

1 worker / 100 users was not run on the real servers.

**Compared with the in-memory runs above (same day, same laptop, same workload):**

| setting | in memory (fakeredis + mongomock) p95 | real Redis + MongoDB p95 |
|---|---|---|
| 1 worker, 50 users | 190 ms | **69 ms** |
| 4 workers, 50 users | 33 ms | **28 ms** |
| 4 workers, 100 users | 71 ms, 0% fail-open | **43 ms, 0% fail-open** |

The real servers are faster, not slower, although each check now makes network round trips. The in-memory
substitutes run inside the Python worker and take its CPU (and its GIL) for every feature read and write and every
stored document; Redis and MongoDB do that work in their own processes. The extra round trips are small on
localhost: one feature read through a real Redis pipeline takes 1.1 ms at p95
(`docs/v3/results_feature_parity_real.md`). The end-to-end check over all 4,496 v3 test payments also passes on the
real servers, with a server-side p95 of 22.8 ms against 32.8 ms in memory (`docs/v3/results_precheck_check_real.md`).
Servers on another machine would add the network latency between the machines.
