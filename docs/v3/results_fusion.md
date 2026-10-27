# Hybrid fusion and ablation (time-based split, mean ± std over 3 seeds)

Fusion weight w and the threshold are chosen on the validation period and frozen for the test period.

| Model | PR_AUC | ROC_AUC | Precision | Recall | F1 | XGB weight w |
|---|---|---|---|---|---|---|
| XGBoost A+B+C | 0.736 ± 0.004 | 0.850 ± 0.002 | 0.911 ± 0.018 | 0.652 ± 0.006 | 0.760 ± 0.003 | - |
| GraphSAGE | 0.684 ± 0.011 | 0.866 ± 0.002 | 0.787 ± 0.005 | 0.617 ± 0.014 | 0.691 ± 0.009 | - |
| XGBoost A+B | 0.693 ± 0.002 | 0.841 ± 0.001 | 0.867 ± 0.019 | 0.587 ± 0.010 | 0.700 ± 0.008 | - |
| XGBoost A+B + GraphSAGE | 0.748 ± 0.003 | 0.867 ± 0.003 | 0.912 ± 0.014 | 0.648 ± 0.014 | 0.758 ± 0.004 | 0.50 |
| XGBoost A+B+C + GraphSAGE | 0.754 ± 0.003 | 0.860 ± 0.003 | 0.902 ± 0.008 | 0.687 ± 0.005 | 0.780 ± 0.000 | 0.67 |

Reading guide
- `XGBoost A+B + GraphSAGE` vs `XGBoost A+B`: does the learned graph add value when handcrafted graph features are absent?
- `XGBoost A+B+C + GraphSAGE` vs `XGBoost A+B+C`: does it add anything on top of the handcrafted graph features?
