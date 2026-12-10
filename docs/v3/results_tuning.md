# XGBoost tuning (validation PR-AUC, mean ± std over seeds [42, 43, 44])

Script: `ml/tune_xgb.py --n 30`. Candidates: the current settings + 30 random settings from the grid below, per model. Chosen by validation PR-AUC only; a candidate replaces the current settings only if it is better by more than one standard deviation across seeds. Test PR-AUC is shown for the old and the chosen settings only, and was not used to choose.

Grid: n_estimators [200, 300, 500, 800]; max_depth [3, 4, 5, 6, 8]; learning_rate [0.03, 0.05, 0.08, 0.1]; subsample [0.7, 0.8, 1.0]; colsample_bytree [0.6, 0.8, 1.0]; min_child_weight [1, 3, 5]; reg_lambda [1, 3, 10].


## full model (20,077 train / 4,925 validation / 4,998 test rows)

| setting | validation PR-AUC | test PR-AUC |
|---|---|---|
| current: n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8 | 0.7189 ± 0.0008 | 0.7340 ± 0.0013 |
| best found: n_estimators=200, max_depth=8, learning_rate=0.03, subsample=1.0, colsample_bytree=0.6, min_child_weight=5, reg_lambda=1 | 0.7364 ± 0.0006 | 0.7520 ± 0.0005 |

**Chosen: the best found setting.**

Top 5 by validation PR-AUC:

| # | setting | validation PR-AUC |
|---|---|---|
| 1 | n_estimators=200, max_depth=8, learning_rate=0.03, subsample=1.0, colsample_bytree=0.6, min_child_weight=5, reg_lambda=1 | 0.7364 ± 0.0006 |
| 2 | n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6, min_child_weight=3, reg_lambda=1 | 0.7313 ± 0.0035 |
| 3 | n_estimators=300, max_depth=6, learning_rate=0.03, subsample=1.0, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1 | 0.7305 ± 0.0016 |
| 4 | n_estimators=500, max_depth=5, learning_rate=0.05, subsample=1.0, colsample_bytree=1.0, min_child_weight=1, reg_lambda=10 | 0.7303 ± 0.0000 |
| 5 | n_estimators=500, max_depth=6, learning_rate=0.03, subsample=0.7, colsample_bytree=1.0, min_child_weight=5, reg_lambda=3 | 0.7299 ± 0.0021 |

## precheck model (18,139 train / 4,450 validation / 4,496 test rows)

| setting | validation PR-AUC | test PR-AUC |
|---|---|---|
| current: n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8 | 0.6866 ± 0.0015 | 0.7136 ± 0.0011 |
| best found: n_estimators=200, max_depth=6, learning_rate=0.05, subsample=1.0, colsample_bytree=0.6, min_child_weight=1, reg_lambda=3 | 0.7003 ± 0.0014 | 0.7230 ± 0.0039 |

**Chosen: the best found setting.**

Top 5 by validation PR-AUC:

| # | setting | validation PR-AUC |
|---|---|---|
| 1 | n_estimators=200, max_depth=6, learning_rate=0.05, subsample=1.0, colsample_bytree=0.6, min_child_weight=1, reg_lambda=3 | 0.7003 ± 0.0014 |
| 2 | n_estimators=500, max_depth=5, learning_rate=0.05, subsample=1.0, colsample_bytree=0.6, min_child_weight=5, reg_lambda=1 | 0.6983 ± 0.0023 |
| 3 | n_estimators=300, max_depth=6, learning_rate=0.03, subsample=0.8, colsample_bytree=0.6, min_child_weight=3, reg_lambda=3 | 0.6973 ± 0.0011 |
| 4 | n_estimators=500, max_depth=5, learning_rate=0.05, subsample=1.0, colsample_bytree=0.6, min_child_weight=5, reg_lambda=10 | 0.6963 ± 0.0010 |
| 5 | n_estimators=800, max_depth=4, learning_rate=0.03, subsample=1.0, colsample_bytree=0.8, min_child_weight=1, reg_lambda=3 | 0.6939 ± 0.0008 |
