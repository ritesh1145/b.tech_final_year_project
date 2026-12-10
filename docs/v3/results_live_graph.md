# Live GraphSAGE score fused into the API

Train days 0-119 | validation 120-149 | test 150-179. Mean ± std over seeds [42, 43, 44, 45, 46]: for each seed, XGBoost trained with that seed and GraphSAGE
trained with that seed (`gnn_prob_s<seed>` in gnn_preds.csv). Script: `ml/fusion_live.py`.

Fusion as in `ml/fusion.py`: fused = w x XGBoost + (1 - w) x GraphSAGE, w in 0, 0.1, ..., 1 chosen by validation
PR-AUC. Both rows are then calibrated with isotonic regression on the validation days and banded with the rule in
`ml/risk.py` (High = validation precision 0.8, Medium = validation recall 0.9
with an alert budget of 0.1), so the two rows are compared on equal terms. Test days only for the numbers.

## 1. Pre-payment check (`POST /api/precheck`, payments only)
18,139 train / 4,450 validation / 4,496 test payments, 7.2% fraud in test.

| Model | PR AUC | ROC AUC | Precision High | Recall High | Precision Medium | Recall Medium | Alert rate |
|---|---|---|---|---|---|---|---|
| XGBoost alone | 0.709 ± 0.003 | 0.850 ± 0.002 | 0.813 ± 0.034 | 0.659 ± 0.009 | 0.506 ± 0.026 | 0.715 ± 0.010 | 0.102 ± 0.006 |
| XGBoost + GraphSAGE (fused) | 0.722 ± 0.005 | 0.859 ± 0.007 | 0.834 ± 0.017 | 0.676 ± 0.005 | 0.643 ± 0.069 | 0.708 ± 0.016 | 0.080 ± 0.010 |

w chosen per seed: 0.7, 0.7, 0.8, 0.8, 0.7.

**Deployed** (`fusion_precheck.joblib`, saved precheck model + GraphSAGE seed 42): w = 0.7 (XGBoost) / 0.3 (GraphSAGE); fused-score thresholds Medium >= 0.087, High >= 0.312. Test PR-AUC 0.706 -> 0.722, recall at High 0.641 -> 0.672, share of checks >= Medium 0.091 -> 0.097.

## 2. Full-context check (`GET /api/analyze-txn`, every row, uses the SMS)
20,077 train / 4,925 validation / 4,998 test rows, 7.5% fraud in test.

| Model | PR AUC | ROC AUC | Precision High | Recall High | Precision Medium | Recall Medium | Alert rate |
|---|---|---|---|---|---|---|---|
| XGBoost alone | 0.733 ± 0.003 | 0.865 ± 0.002 | 0.804 ± 0.024 | 0.697 ± 0.005 | 0.553 ± 0.020 | 0.742 ± 0.007 | 0.100 ± 0.005 |
| XGBoost + GraphSAGE (fused) | 0.748 ± 0.002 | 0.869 ± 0.002 | 0.866 ± 0.032 | 0.694 ± 0.015 | 0.580 ± 0.063 | 0.753 ± 0.007 | 0.098 ± 0.010 |

w chosen per seed: 0.8, 0.8, 0.8, 0.8, 0.8.

**Deployed** (`fusion_full.joblib`, saved xgb_abc + GraphSAGE seed 42): w = 0.8 (XGBoost) / 0.2 (GraphSAGE); fused-score thresholds Medium >= 0.091, High >= 0.444. Test PR-AUC 0.727 -> 0.746, recall at High 0.694 -> 0.673, share of checks >= Medium 0.100 -> 0.079.

## How the API uses it
`backend/services/graph_service.py` `graph_score()` scores (user, payee, device, amount, time) with the cached
GraphSAGE embeddings of the graph before that day (`ml/graph/live_score.py`, `GraphScorer`) and the fusion above.
The risk score and band of `/api/precheck` and `/api/analyze-txn` are then the fused, calibrated score and its
thresholds; the XGBoost-only score is kept in the response (`graph_score.xgb_score`). If torch or graphsage.pt is
missing, the embeddings for that day are not ready yet, or the graph score is slower than its budget, the check
falls back to the XGBoost-only score and thresholds, and `/api/health` (`graph_score`) says why and how often.
When the graph pushes the score up, one reason line says so. Agreement with the offline pipeline and latency:
`results_precheck_check.md`.
