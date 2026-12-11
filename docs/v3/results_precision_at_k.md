# Experiment E - precision@k (top-k review list)

Script: `ml/evaluation/precision_at_k.py` | data: `data/raw/upi_v3.csv` | Train days 0-119 | validation 120-149 | test 150-179 |
mean ± std over seeds [42, 43, 44, 45, 46]. precision@k = share of fraud among the k test transactions with the highest score.
Fused = w x XGBoost + (1 - w) x GraphSAGE with w chosen on validation PR-AUC (per seed).

## Full model (all transactions, SMS + history + graph features)
Test transactions: 4,998, of which fraud: 373 (7.5%; precision of a random list).
Fusion weight w per seed: 0.8, 0.8, 0.8, 0.8, 0.8. Deployed in the API (`fusion_full.joblib`, xgboost-full-v1+graphsage): w = 0.8 with GraphSAGE seed 42, the same w as the seed-42 row here.

| model | precision@10 | precision@50 | precision@100 | precision@500 |
|---|---|---|---|---|
| best possible (all fraud first) | 1.000 | 1.000 | 1.000 | 0.746 |
| XGBoost | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.980 ± 0.006 | 0.555 ± 0.004 |
| GraphSAGE | 0.900 ± 0.000 | 0.976 ± 0.008 | 0.976 ± 0.005 | 0.521 ± 0.012 |
| Fused | 1.000 ± 0.000 | 0.980 ± 0.000 | 0.990 ± 0.000 | 0.561 ± 0.004 |

## Pre-payment model (payments only, what the app shows before paying)
Test transactions: 4,496, of which fraud: 323 (7.2%; precision of a random list).
Fusion weight w per seed: 0.7, 0.7, 0.8, 0.8, 0.7. Deployed in the API (`fusion_precheck.joblib`, xgb-precheck-v2+graphsage): w = 0.7 with GraphSAGE seed 42, the same w as the seed-42 row here.

| model | precision@10 | precision@50 | precision@100 | precision@500 |
|---|---|---|---|---|
| best possible (all fraud first) | 1.000 | 1.000 | 1.000 | 0.646 |
| XGBoost | 1.000 ± 0.000 | 0.980 ± 0.000 | 0.982 ± 0.004 | 0.466 ± 0.004 |
| GraphSAGE | 0.980 ± 0.040 | 0.988 ± 0.010 | 0.952 ± 0.022 | 0.445 ± 0.010 |
| Fused | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.476 ± 0.003 |
