# Hybrid fusion and ablation (time-based split, mean ± std over 5 seeds)

Fusion weight w and the threshold are chosen on the validation period and frozen for the test period.

| Model | PR_AUC | ROC_AUC | Precision | Recall | F1 | XGB weight w |
|---|---|---|---|---|---|---|
| XGBoost A+B+C | 0.753 ± 0.001 | 0.860 ± 0.001 | 0.881 ± 0.042 | 0.668 ± 0.018 | 0.759 ± 0.009 | - |
| GraphSAGE | 0.688 ± 0.012 | 0.868 ± 0.003 | 0.773 ± 0.019 | 0.624 ± 0.014 | 0.690 ± 0.008 | - |
| XGBoost A+B | 0.702 ± 0.001 | 0.846 ± 0.002 | 0.891 ± 0.009 | 0.571 ± 0.008 | 0.696 ± 0.005 | - |
| XGBoost A+B + GraphSAGE | 0.753 ± 0.003 | 0.871 ± 0.002 | 0.895 ± 0.016 | 0.659 ± 0.006 | 0.759 ± 0.006 | 0.48 |
| XGBoost A+B+C + GraphSAGE | 0.763 ± 0.001 | 0.864 ± 0.001 | 0.905 ± 0.002 | 0.680 ± 0.006 | 0.777 ± 0.004 | 0.80 |

Reading guide
- `XGBoost A+B + GraphSAGE` vs `XGBoost A+B`: does the learned graph add value when handcrafted graph features are absent?
- `XGBoost A+B+C + GraphSAGE` vs `XGBoost A+B+C`: does it add anything on top of the handcrafted graph features?
