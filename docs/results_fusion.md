# Hybrid fusion and ablation (time-based split, mean ± std over 5 seeds)

Fusion weight w and the threshold are chosen on the validation period and frozen for the test period.

| Model | PR_AUC | ROC_AUC | Precision | Recall | F1 | XGB weight w |
|---|---|---|---|---|---|---|
| XGBoost A+B+C | 0.993 ± 0.000 | 0.999 ± 0.000 | 0.969 ± 0.005 | 0.953 ± 0.005 | 0.961 ± 0.001 | - |
| GraphSAGE | 0.873 ± 0.021 | 0.981 ± 0.005 | 0.852 ± 0.066 | 0.688 ± 0.049 | 0.758 ± 0.030 | - |
| XGBoost A+B | 0.975 ± 0.000 | 0.995 ± 0.000 | 0.884 ± 0.014 | 0.942 ± 0.006 | 0.912 ± 0.005 | - |
| XGBoost A+B + GraphSAGE | 0.986 ± 0.001 | 0.998 ± 0.000 | 0.906 ± 0.010 | 0.959 ± 0.010 | 0.931 ± 0.006 | 0.64 |
| XGBoost A+B+C + GraphSAGE | 0.993 ± 0.000 | 0.999 ± 0.000 | 0.969 ± 0.005 | 0.953 ± 0.005 | 0.961 ± 0.001 | 1.00 |

Reading guide
- `XGBoost A+B + GraphSAGE` vs `XGBoost A+B`: does the learned graph add value when handcrafted graph features are absent?
- `XGBoost A+B+C + GraphSAGE` vs `XGBoost A+B+C`: does it add anything on top of the handcrafted graph features?
