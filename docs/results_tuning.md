# XGBoost tuning (validation PR-AUC, mean ± std over seeds [42, 43, 44])

Script: `ml/tune_xgb.py --n 30`. Candidates: the current settings + 30 random settings from the grid below, per model. Chosen by validation PR-AUC only; a candidate replaces the current settings only if it is better by more than one standard deviation across seeds. Test PR-AUC is shown for the old and the chosen settings only, and was not used to choose.

Grid: n_estimators [200, 300, 500, 800]; max_depth [3, 4, 5, 6, 8]; learning_rate [0.03, 0.05, 0.08, 0.1]; subsample [0.7, 0.8, 1.0]; colsample_bytree [0.6, 0.8, 1.0]; min_child_weight [1, 3, 5]; reg_lambda [1, 3, 10].


## full model (10,034 train / 2,547 validation / 2,419 test rows)

| setting | validation PR-AUC | test PR-AUC |
|---|---|---|
| current: n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8 | 0.9894 ± 0.0005 | 0.9929 ± 0.0004 |
| best found: n_estimators=500, max_depth=5, learning_rate=0.05, subsample=1.0, colsample_bytree=1.0, min_child_weight=1, reg_lambda=10 | 0.9899 ± 0.0000 | 0.9922 ± 0.0000 |

**Kept the current setting**: the best found is not better by more than one standard deviation.

Top 5 by validation PR-AUC:

| # | setting | validation PR-AUC |
|---|---|---|
| 1 | n_estimators=500, max_depth=5, learning_rate=0.05, subsample=1.0, colsample_bytree=1.0, min_child_weight=1, reg_lambda=10 | 0.9899 ± 0.0000 |
| 2 | n_estimators=200, max_depth=5, learning_rate=0.08, subsample=1.0, colsample_bytree=0.8, min_child_weight=1, reg_lambda=10 | 0.9897 ± 0.0001 |
| 3 | n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8 | 0.9894 ± 0.0005 |
| 4 | n_estimators=300, max_depth=6, learning_rate=0.03, subsample=1.0, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1 | 0.9893 ± 0.0002 |
| 5 | n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, min_child_weight=3, reg_lambda=1 | 0.9889 ± 0.0002 |

## precheck model (9,880 train / 2,513 validation / 2,390 test rows)

| setting | validation PR-AUC | test PR-AUC |
|---|---|---|
| current: n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8 | 0.9843 ± 0.0008 | 0.9905 ± 0.0003 |
| best found: n_estimators=200, max_depth=4, learning_rate=0.08, subsample=0.7, colsample_bytree=1.0, min_child_weight=1, reg_lambda=1 | 0.9852 ± 0.0012 | 0.9904 ± 0.0007 |

**Kept the current setting**: the best found is not better by more than one standard deviation.

Top 5 by validation PR-AUC:

| # | setting | validation PR-AUC |
|---|---|---|
| 1 | n_estimators=200, max_depth=4, learning_rate=0.08, subsample=0.7, colsample_bytree=1.0, min_child_weight=1, reg_lambda=1 | 0.9852 ± 0.0012 |
| 2 | n_estimators=300, max_depth=3, learning_rate=0.1, subsample=0.7, colsample_bytree=0.6, min_child_weight=1, reg_lambda=1 | 0.9850 ± 0.0007 |
| 3 | n_estimators=800, max_depth=4, learning_rate=0.03, subsample=1.0, colsample_bytree=0.8, min_child_weight=1, reg_lambda=3 | 0.9846 ± 0.0002 |
| 4 | n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.7, colsample_bytree=1.0, min_child_weight=3, reg_lambda=10 | 0.9845 ± 0.0002 |
| 5 | n_estimators=300, max_depth=3, learning_rate=0.08, subsample=1.0, colsample_bytree=0.6, min_child_weight=1, reg_lambda=1 | 0.9843 ± 0.0002 |
