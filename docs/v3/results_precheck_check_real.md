# /api/precheck end-to-end check - PASS

Script: `ml/evaluation/precheck_check.py` | data: `data/raw/upi_v3.csv` |
Train days 0-119 | validation 120-149 | test 150-179 | model xgb-precheck-v2 | feature store: redis (redis://localhost:6379/2) | storage: mongodb.

The live feature store was loaded with the 25,002 transactions before the test period (44.5 s). Then every
test-period payment (4,496 checks) was sent through the real `POST /api/precheck` endpoint in time order with its
original details; the other 502 test rows (SMS without a payment, incoming credits) were added
to the store directly.

| check | result |
|---|---|
| feature values stored by the API vs offline features (31 per check) | **0 mismatches** of 139,376 |
| API risk score vs trained model + calibrator (+ fusion) on the offline features | max difference 0 (scores are rounded to 3 decimals) |
| live GraphSAGE probability vs offline gnn_preds.csv (seed 42) | max difference 1.19e-07 over 4,496 checks |
| checks scored with the fused score (xgb-precheck-v2+graphsage, w = 0.7) | **4,496 of 4,496**; fallbacks to XGBoost alone: 0  |

## Risk bands of the checks (rows = band, columns = is_fraud)
API score (fused when the graph score was used):

| band | legit | fraud |
|---|---|---|
| High | 40 | 217 |
| Low | 3973 | 88 |
| Medium | 160 | 18 |

XGBoost alone on the same checks (its own calibration and thresholds, i.e. without the graph score):

| band | legit | fraud |
|---|---|---|
| High | 58 | 214 |
| Low | 3990 | 96 |
| Medium | 125 | 13 |

## Server-side latency per check (latency_ms: features from Redis, model, graph score, SHAP, fraud type, storage)
| mean | p50 | p95 | p99 | max |
|---|---|---|---|---|
| 13.8 ms | 12.8 ms | 22.8 ms | 29.4 ms | 77.7 ms |

Guide target: p95 < 200 ms. In-process test client against a real Redis 7.4 and MongoDB 7.0 (Docker, same laptop,
11 Dec 2026; `STORAGE=mongo`, `MONGO_DB=upi_fraud_check`, `REDIS_URL=redis://localhost:6379/2`). The in-memory run of
the same check is `results_precheck_check.md` (p95 32.8 ms).
