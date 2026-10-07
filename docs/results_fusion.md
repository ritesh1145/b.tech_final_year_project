# Hybrid fusion and ablation (time-based split, mean ± std over 3 seeds)

Fusion weight w and the threshold are chosen on the validation period and frozen for the test period.

| Model | PR_AUC | ROC_AUC | Precision | Recall | F1 | XGB weight w |
|---|---|---|---|---|---|---|
| XGBoost A+B+C | 0.993 ± 0.000 | 0.999 ± 0.000 | 0.960 ± 0.010 | 0.963 ± 0.004 | 0.962 ± 0.004 | - |
| GraphSAGE | 0.876 ± 0.019 | 0.983 ± 0.004 | 0.826 ± 0.051 | 0.708 ± 0.068 | 0.758 ± 0.021 | - |
| XGBoost A+B | 0.974 ± 0.001 | 0.994 ± 0.001 | 0.891 ± 0.020 | 0.945 ± 0.008 | 0.917 ± 0.008 | - |
| XGBoost A+B + GraphSAGE | 0.986 ± 0.001 | 0.999 ± 0.000 | 0.936 ± 0.019 | 0.952 ± 0.011 | 0.944 ± 0.004 | 0.60 |
| XGBoost A+B+C + GraphSAGE | 0.993 ± 0.001 | 0.999 ± 0.000 | 0.955 ± 0.018 | 0.963 ± 0.004 | 0.959 ± 0.008 | 0.97 |

Reading guide
- `XGBoost A+B + GraphSAGE` vs `XGBoost A+B`: does the learned graph add value when handcrafted graph features are absent?
- `XGBoost A+B+C + GraphSAGE` vs `XGBoost A+B+C`: does it add anything on top of the handcrafted graph features?
