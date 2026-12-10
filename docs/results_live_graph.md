# Live GraphSAGE score fused into the API

Train days 0-59 | validation 60-74 | test 75-89. Mean ± std over seeds [42, 43, 44, 45, 46]: for each seed, XGBoost trained with that seed and GraphSAGE
trained with that seed (`gnn_prob_s<seed>` in gnn_preds.csv). Script: `ml/fusion_live.py`.

Fusion as in `ml/fusion.py`: fused = w x XGBoost + (1 - w) x GraphSAGE, w in 0, 0.1, ..., 1 chosen by validation
PR-AUC. Both rows are then calibrated with isotonic regression on the validation days and banded with the rule in
`ml/risk.py` (High = validation precision 0.8, Medium = validation recall 0.9
with an alert budget of 0.1), so the two rows are compared on equal terms. Test days only for the numbers.

## 1. Pre-payment check (`POST /api/precheck`, payments only)
9,880 train / 2,513 validation / 2,390 test payments, 7.9% fraud in test.

| Model | PR AUC | ROC AUC | Precision High | Recall High | Precision Medium | Recall Medium | Alert rate |
|---|---|---|---|---|---|---|---|
| XGBoost alone | 0.970 ± 0.008 | 0.998 ± 0.000 | 0.819 ± 0.016 | 0.981 ± 0.004 | 0.819 ± 0.016 | 0.981 ± 0.004 | 0.094 ± 0.002 |
| XGBoost + GraphSAGE (fused) | 0.971 ± 0.008 | 0.998 ± 0.000 | 0.816 ± 0.011 | 0.983 ± 0.002 | 0.816 ± 0.011 | 0.983 ± 0.002 | 0.095 ± 0.001 |

w chosen per seed: 1.0, 1.0, 1.0, 0.9, 1.0.

**Deployed** (`fusion_precheck.joblib`, saved precheck model + GraphSAGE seed 42): w = 1.0 (XGBoost) / 0.0 (GraphSAGE); fused-score thresholds Medium >= 0.091, High >= 0.091. Test PR-AUC 0.969 -> 0.969, recall at High 0.979 -> 0.979, share of checks >= Medium 0.095 -> 0.095.

## 2. Full-context check (`GET /api/analyze-txn`, every row, uses the SMS)
10,034 train / 2,547 validation / 2,419 test rows, 9.0% fraud in test.

| Model | PR AUC | ROC AUC | Precision High | Recall High | Precision Medium | Recall Medium | Alert rate |
|---|---|---|---|---|---|---|---|
| XGBoost alone | 0.979 ± 0.003 | 0.999 ± 0.000 | 0.870 ± 0.053 | 0.980 ± 0.007 | 0.870 ± 0.053 | 0.980 ± 0.007 | 0.101 ± 0.007 |
| XGBoost + GraphSAGE (fused) | 0.979 ± 0.003 | 0.999 ± 0.000 | 0.870 ± 0.053 | 0.980 ± 0.007 | 0.870 ± 0.053 | 0.980 ± 0.007 | 0.101 ± 0.007 |

w chosen per seed: 1.0, 1.0, 1.0, 1.0, 1.0.

**Deployed** (`fusion_full.joblib`, saved xgb_abc + GraphSAGE seed 42): w = 1.0 (XGBoost) / 0.0 (GraphSAGE); fused-score thresholds Medium >= 0.056, High >= 0.056. Test PR-AUC 0.979 -> 0.979, recall at High 0.995 -> 0.995, share of checks >= Medium 0.114 -> 0.114.

## How the API uses it
`backend/services/graph_service.py` `graph_score()` scores (user, payee, device, amount, time) with the cached
GraphSAGE embeddings of the graph before that day (`ml/graph/live_score.py`, `GraphScorer`) and the fusion above.
The risk score and band of `/api/precheck` and `/api/analyze-txn` are then the fused, calibrated score and its
thresholds; the XGBoost-only score is kept in the response (`graph_score.xgb_score`). If torch or graphsage.pt is
missing, the embeddings for that day are not ready yet, or the graph score is slower than its budget, the check
falls back to the XGBoost-only score and thresholds, and `/api/health` (`graph_score`) says why and how often.
When the graph pushes the score up, one reason line says so. Agreement with the offline pipeline and latency:
`results_precheck_check.md`.
