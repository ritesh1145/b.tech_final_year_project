# Load test with Locust (10 / 50 / 100 users)

Script: `ml/evaluation/load_test.py` (runs `ml/evaluation/locustfile.py`). Run on 10 Dec 2026,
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
| 1 | 10 | 1165 | 6.5 | 0.00% | 25 | 90 | 230 | 578 | 99 | 68 | 0.00% | 100% | yes |
| 1 | 50 | 5101 | 29.1 | 0.00% | 110 | 690 | 1000 | 1358 | 700 | 630 | 0.00% | 90% | no |
| 1 | 100 | 5371 | 31.6 | 0.00% | 1500 | 3600 | 4400 | 5395 | 3700 | 2800 | 47.55% | 73% | no |
| 4 | 10 | 1172 | 6.6 | 0.00% | 24 | 40 | 71 | 583 | 40 | 41 | 0.00% | 100% | yes |
| 4 | 50 | 5614 | 32.0 | 0.00% | 31 | 110 | 970 | 2264 | 110 | 120 | 0.63% | 99% | yes |
| 4 | 100 | 8118 | 47.7 | 0.15% | 28 | 97 | 410 | 4858 | 99 | 82 | 0.25% | 100% | yes |

![Load test](images/load_test.png)

Raw Locust summaries: `docs/load_runs/*.json`.
Real MongoDB / Redis: not run - Docker is not installed on this laptop, so the comparison at 50 users on real servers is still open.

## Findings (10 Dec 2026, code with the live GraphSAGE fusion merged)
- **10 phone users (about 7 checks/s): inside the target.** One worker: p95 90 ms, 0 errors, no fail-open; every
  pre-payment answer used the fused XGBoost + GraphSAGE score.
- **50 users (about 33 checks/s) is past what one worker can do within 200 ms.** It kept up (29.1 checks/s, no
  errors, no fail-open) but p95 rose to 690 ms, and 10% of pre-payment checks fell back to XGBoost alone because the
  graph score went over its 50 ms budget while the CPU was busy.
- **100 users saturates one worker:** 31.6 checks/s, p95 3.6 s, 47.6% of checks would fail open in the app, and
  27% of answers fell back to XGBoost alone.
- **4 workers handle 50 and 100 users inside the target:** p95 110 ms and 97 ms, fail-open 0.63% and 0.25%,
  99-100% fused. At 100 users Locust only reached 47.7 checks/s (about 67 offered): the load generator shares the
  4 CPUs with four server processes, so this is a lower bound. 0.15% errors (status not kept by Locust's summary).
- **Cost of the fusion under load (same test before the merge, one worker):** p95 at 50 users 390 -> 690 ms,
  fail-open at 100 users 38.3% -> 47.6%, p95 at 10 users 35 -> 90 ms (still far
  below the target). The pre-fusion summaries are not kept in `docs/load_runs/`; the numbers are from the report
  committed earlier today (de2a3da).
- **Graceful degradation works:** under overload the graph score falls back to XGBoost alone instead of slowing
  the answer further, and no request failed at one worker.
