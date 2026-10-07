# Robustness and calibration (XGBoost, time-based split, mean ± std over 3 seeds)

## Robustness
| Experiment | PR_AUC | ΔPR-AUC vs R0 | Precision | Recall | F1 |
|---|---|---|---|---|---|
| R0 baseline (36 features) | 0.992 ± 0.000 | +0.000 | 0.963 ± 0.006 | 0.962 ± 0.002 | 0.962 ± 0.003 |
| R1 without sender-header features | 0.992 ± 0.000 | +0.000 | 0.962 ± 0.011 | 0.962 ± 0.006 | 0.962 ± 0.004 |
| R2 without easy text cues | 0.991 ± 0.000 | -0.001 | 0.963 ± 0.004 | 0.957 ± 0.004 | 0.960 ± 0.001 |
| R3 without ALL SMS-content features | 0.990 ± 0.000 | -0.002 | 0.964 ± 0.007 | 0.957 ± 0.009 | 0.961 ± 0.003 |
| R4 test amounts with +-30% noise | 0.992 ± 0.000 | +0.000 | 0.960 ± 0.010 | 0.959 ± 0.004 | 0.959 ± 0.004 |
| R5 trained on last 30 days only | 0.990 ± 0.001 | -0.002 | 0.948 ± 0.012 | 0.968 ± 0.000 | 0.957 ± 0.006 |
| R6 trained on first 30 days only (stale) | 0.991 ± 0.000 | -0.001 | 0.937 ± 0.027 | 0.959 ± 0.013 | 0.947 ± 0.008 |

## Calibration (test period, seed 42)
| Probabilities | Brier | ECE |
|---|---|---|
| raw XGBoost | 0.0059 | 0.0060 |
| isotonic-calibrated (fit on validation) | 0.0057 | 0.0035 |

Lower Brier and ECE are better. Calibration only matters if the app shows the score as a probability.
