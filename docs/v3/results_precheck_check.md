# /api/precheck end-to-end check - PASS

Script: `ml/evaluation/precheck_check.py` | data: `data/raw/upi_v3.csv` |
Train days 0-119 | validation 120-149 | test 150-179 | model xgb-precheck-v1 | feature store: fakeredis (in-memory, lost on restart) | storage: memory (data is lost on restart).

The live feature store was loaded with the 25,002 transactions before the test period (13.3 s). Then every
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
| High | 25 | 205 |
| Low | 1353 | 27 |
| Medium | 2795 | 91 |

## Server-side latency per check (latency_ms: features from Redis, model, SHAP, fraud type, storage)
| mean | p50 | p95 | p99 | max |
|---|---|---|---|---|
| 7.5 ms | 7.2 ms | 12.0 ms | 14.3 ms | 77.8 ms |

Guide target: p95 < 200 ms. In-process test client, in-memory Redis and MongoDB: real servers add one network round trip
each for the feature read, the feature write and the storage write.
