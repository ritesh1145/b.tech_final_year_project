# /api/precheck end-to-end check - PASS

Script: `ml/evaluation/precheck_check.py` | data: `data/raw/upi_v3.csv` |
Train days 0-119 | validation 120-149 | test 150-179 | model xgb-precheck-v2 | feature store: fakeredis (in-memory, lost on restart) | storage: memory (data is lost on restart).

The live feature store was loaded with the 25,002 transactions before the test period (15.8 s). Then every
test-period payment (4,496 checks) was sent through the real `POST /api/precheck` endpoint in time order with its
original details; the other 502 test rows (SMS without a payment, incoming credits) were added
to the store directly.

| check | result |
|---|---|
| feature values stored by the API vs offline features (31 per check) | **0 mismatches** of 139,376 |
| API risk score vs trained model + calibrator on the offline features | max difference 0 (scores are rounded to 3 decimals) |

## Risk bands of the checks (rows = band, columns = is_fraud)
| band | legit | fraud |
|---|---|---|
| High | 58 | 214 |
| Low | 3990 | 96 |
| Medium | 125 | 13 |

## Server-side latency per check (latency_ms: features from Redis, model, SHAP, fraud type, storage)
| mean | p50 | p95 | p99 | max |
|---|---|---|---|---|
| 10.6 ms | 10.1 ms | 17.9 ms | 23.5 ms | 204.8 ms |

Guide target: p95 < 200 ms. In-process test client, in-memory Redis and MongoDB: real servers add one network round trip
each for the feature read, the feature write and the storage write.
