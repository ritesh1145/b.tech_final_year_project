# /api/precheck end-to-end check - PASS

Script: `ml/evaluation/precheck_check.py` | data: `data/raw/upi_v2.csv` |
Train days 0-59 | validation 60-74 | test 75-89 | model xgb-precheck-v2 | feature store: fakeredis (in-memory, lost on restart) | storage: memory (data is lost on restart).

The live feature store was loaded with the 12,581 transactions before the test period (34.2 s). Then every
test-period payment (2,390 checks) was sent through the real `POST /api/precheck` endpoint in time order with its
original details; the other 29 test rows (SMS without a payment, incoming credits) were added
to the store directly.

| check | result |
|---|---|
| feature values stored by the API vs offline features (26 per check) | **0 mismatches** of 62,140 |
| API risk score vs trained model + calibrator (+ fusion) on the offline features | max difference 0 (scores are rounded to 3 decimals) |
| live GraphSAGE probability vs offline gnn_preds.csv (seed 42) | max difference 1.19e-07 over 2,390 checks |
| checks scored with the fused score (xgb-precheck-v2+graphsage, w = 1.0) | **2,390 of 2,390**; fallbacks to XGBoost alone: 0  |

## Risk bands of the checks (rows = band, columns = is_fraud)
API score (fused when the graph score was used):

| band | legit | fraud |
|---|---|---|
| High | 43 | 184 |
| Low | 2159 | 4 |

XGBoost alone on the same checks (its own calibration and thresholds, i.e. without the graph score):

| band | legit | fraud |
|---|---|---|
| High | 43 | 184 |
| Low | 2159 | 4 |

## Server-side latency per check (latency_ms: features from Redis, model, graph score, SHAP, fraud type, storage)
| mean | p50 | p95 | p99 | max |
|---|---|---|---|---|
| 17.1 ms | 16.0 ms | 24.9 ms | 33.4 ms | 112.3 ms |

Guide target: p95 < 200 ms. In-process test client, in-memory Redis and MongoDB: real servers add one network round trip
each for the feature read, the feature write and the storage write.
