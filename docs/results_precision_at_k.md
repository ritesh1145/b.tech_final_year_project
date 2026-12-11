# Experiment E - precision@k (top-k review list)

Script: `ml/evaluation/precision_at_k.py` | data: `data/raw/upi_v2.csv` | Train days 0-59 | validation 60-74 | test 75-89 |
mean ± std over seeds [42, 43, 44, 45, 46]. precision@k = share of fraud among the k test transactions with the highest score.
Fused = w x XGBoost + (1 - w) x GraphSAGE with w chosen on validation PR-AUC (per seed).

## Full model (all transactions, SMS + history + graph features)
Test transactions: 2,419, of which fraud: 217 (9.0%; precision of a random list).
Fusion weight w per seed: 1.0, 1.0, 1.0, 1.0, 1.0. Deployed in the API (`fusion_full.joblib`, xgboost-full-v1+graphsage): w = 1.0 with GraphSAGE seed 42, the same w as the seed-42 row here.

| model | precision@10 | precision@50 | precision@100 | precision@500 |
|---|---|---|---|---|
| best possible (all fraud first) | 1.000 | 1.000 | 1.000 | 0.434 |
| XGBoost | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.434 ± 0.000 |
| GraphSAGE | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.968 ± 0.013 | 0.422 ± 0.005 |
| Fused | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.434 ± 0.000 |

## Pre-payment model (payments only, what the app shows before paying)
Test transactions: 2,390, of which fraud: 188 (7.9%; precision of a random list).
Fusion weight w per seed: 1.0, 1.0, 1.0, 0.9, 1.0. Deployed in the API (`fusion_precheck.joblib`, xgb-precheck-v2+graphsage): w = 1.0 with GraphSAGE seed 42, the same w as the seed-42 row here.

| model | precision@10 | precision@50 | precision@100 | precision@500 |
|---|---|---|---|---|
| best possible (all fraud first) | 1.000 | 1.000 | 1.000 | 0.376 |
| XGBoost | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.376 ± 0.000 |
| GraphSAGE | 1.000 ± 0.000 | 0.984 ± 0.015 | 0.918 ± 0.027 | 0.365 ± 0.005 |
| Fused | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.376 ± 0.000 |
