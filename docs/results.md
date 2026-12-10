# Baseline results (time-based split)

Train: days 0-59 (10034 rows, 10.6% fraud) | Validation: days 60-74 (2547) | Test: days 75-89 (2419, 9.0% fraud).
Mean ± std over 5 seeds. Threshold chosen on validation, applied unchanged to test. Primary metric: PR-AUC.

## 1. Model comparison (features A+B+C)
| Experiment | PR_AUC | ROC_AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| LogReg | 0.956 ± 0.000 | 0.994 ± 0.000 | 0.790 ± 0.000 | 0.935 ± 0.000 | 0.857 ± 0.000 |
| RandomForest | 0.988 ± 0.001 | 0.998 ± 0.000 | 0.959 ± 0.005 | 0.961 ± 0.004 | 0.960 ± 0.002 |
| XGBoost | 0.993 ± 0.000 | 0.999 ± 0.000 | 0.969 ± 0.005 | 0.953 ± 0.005 | 0.961 ± 0.001 |
| LightGBM | 0.994 ± 0.000 | 0.999 ± 0.000 | 0.962 ± 0.003 | 0.965 ± 0.002 | 0.964 ± 0.001 |

## 2. Feature-group ablation (XGBoost)
| Experiment | PR_AUC | ROC_AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| XGBoost / A (SMS only) | 0.928 ± 0.001 | 0.982 ± 0.001 | 0.920 ± 0.014 | 0.800 ± 0.012 | 0.856 ± 0.005 |
| XGBoost / A+B (+history) | 0.975 ± 0.000 | 0.995 ± 0.000 | 0.884 ± 0.014 | 0.942 ± 0.006 | 0.912 ± 0.005 |
| XGBoost / A+B+C (+graph) | 0.993 ± 0.000 | 0.999 ± 0.000 | 0.969 ± 0.005 | 0.953 ± 0.005 | 0.961 ± 0.001 |

## 3. Imbalance handling (XGBoost, A+B+C)
| Experiment | PR_AUC | ROC_AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| No weighting | 0.993 ± 0.000 | 0.999 ± 0.000 | 0.964 ± 0.003 | 0.954 ± 0.003 | 0.959 ± 0.002 |
| scale_pos_weight | 0.993 ± 0.000 | 0.999 ± 0.000 | 0.969 ± 0.005 | 0.953 ± 0.005 | 0.961 ± 0.001 |
| SMOTE (train only) | 0.990 ± 0.000 | 0.999 ± 0.000 | 0.964 ± 0.005 | 0.945 ± 0.006 | 0.954 ± 0.002 |

## 4. Final XGBoost (seed 42): recall by fraud scenario on the test set
Threshold 0.762 | false positives on test: 5 legit transactions flagged | single-row latency: 10.32 ms
| fraud_scenario | n_test_frauds | recall |
|---|---|---|
| Mule Fan-In | 60 | 1.0 |
| Phishing | 39 | 0.974 |
| Probe Then Drain | 26 | 1.0 |
| Rapid Burst | 36 | 0.889 |
| Shared-Device Ring | 17 | 0.941 |
| Stealth Fraud | 39 | 0.872 |

## 5. Top-10 XGBoost features (gain importance)
| feature | importance |
|---|---|
| g_user_txn_count_10min | 0.162 |
| g_vpa_distinct_payers_total | 0.151 |
| a_sender_registered | 0.08 |
| a_vpa_scam_word | 0.08 |
| a_amount | 0.077 |
| a_has_refund_word | 0.058 |
| a_log_amount | 0.052 |
| b_hours_since_last | 0.034 |
| a_has_pin_word | 0.033 |
| a_urgency | 0.032 |
