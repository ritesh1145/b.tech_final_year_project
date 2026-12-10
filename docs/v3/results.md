# Baseline results (time-based split)

Train: days 0-119 (20077 rows, 7.5% fraud) | Validation: days 120-149 (4925) | Test: days 150-179 (4998, 7.5% fraud).
Mean ± std over 5 seeds. Threshold chosen on validation, applied unchanged to test. Primary metric: PR-AUC.

## 1. Model comparison (features A+B+C)
| Experiment | PR_AUC | ROC_AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| LogReg | 0.671 ± 0.000 | 0.854 ± 0.000 | 0.871 ± 0.000 | 0.523 ± 0.000 | 0.653 ± 0.000 |
| RandomForest | 0.744 ± 0.002 | 0.876 ± 0.003 | 0.911 ± 0.002 | 0.661 ± 0.006 | 0.766 ± 0.004 |
| XGBoost | 0.753 ± 0.001 | 0.860 ± 0.001 | 0.881 ± 0.042 | 0.668 ± 0.018 | 0.759 ± 0.009 |
| LightGBM | 0.738 ± 0.003 | 0.861 ± 0.002 | 0.909 ± 0.015 | 0.651 ± 0.009 | 0.759 ± 0.006 |

## 2. Feature-group ablation (XGBoost)
| Experiment | PR_AUC | ROC_AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| XGBoost / A (SMS only) | 0.636 ± 0.001 | 0.820 ± 0.002 | 0.866 ± 0.029 | 0.494 ± 0.016 | 0.629 ± 0.006 |
| XGBoost / A+B (+history) | 0.702 ± 0.001 | 0.846 ± 0.002 | 0.891 ± 0.009 | 0.571 ± 0.008 | 0.696 ± 0.005 |
| XGBoost / A+B+C (+graph) | 0.753 ± 0.001 | 0.860 ± 0.001 | 0.881 ± 0.042 | 0.668 ± 0.018 | 0.759 ± 0.009 |

## 3. Imbalance handling (XGBoost, A+B+C)
| Experiment | PR_AUC | ROC_AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| No weighting | 0.761 ± 0.001 | 0.858 ± 0.002 | 0.917 ± 0.009 | 0.656 ± 0.006 | 0.765 ± 0.003 |
| scale_pos_weight | 0.753 ± 0.001 | 0.860 ± 0.001 | 0.881 ± 0.042 | 0.668 ± 0.018 | 0.759 ± 0.009 |
| SMOTE (train only) | 0.722 ± 0.004 | 0.854 ± 0.003 | 0.900 ± 0.024 | 0.611 ± 0.009 | 0.727 ± 0.005 |

## 4. Final XGBoost (seed 42): recall by fraud scenario on the test set
Threshold 0.497 | false positives on test: 50 legit transactions flagged | single-row latency: 9.27 ms
| fraud_scenario | n_test_frauds | recall |
|---|---|---|
| Fake Payment Proof | 14 | 1.0 |
| Investment Scam | 5 | 0.8 |
| Legit Bill Reminder | 3 | 0.0 |
| Legit Collect Request | 1 | 0.0 |
| Legit Credit | 1 | 0.0 |
| Legit Family Fan-Out | 3 | 0.0 |
| Legit High-Value Transfer | 5 | 0.0 |
| Legit Late-Night Food | 3 | 0.0 |
| Legit New Merchant | 12 | 0.0 |
| Legit New P2P | 6 | 0.0 |
| Legit Refund Credit | 1 | 0.0 |
| Legit Regular Payment | 54 | 0.0 |
| Legit Salary Credit | 2 | 0.0 |
| Mule Fan-In | 62 | 0.968 |
| Mule Forwarding | 21 | 1.0 |
| Mule Ring | 10 | 0.9 |
| Phishing | 42 | 0.976 |
| Probe Then Drain | 18 | 1.0 |
| QR Swap | 8 | 0.25 |
| Rapid Burst | 32 | 0.719 |
| Shared-Device Ring | 48 | 0.979 |
| Stealth Fraud | 22 | 0.5 |

## 5. Top-10 XGBoost features (gain importance)
| feature | importance |
|---|---|
| a_vpa_missing | 0.092 |
| a_log_amount | 0.076 |
| g_vpa_distinct_payers_total | 0.07 |
| a_amount | 0.065 |
| g_user_txn_count_10min | 0.06 |
| a_has_pin_word | 0.046 |
| a_urgency | 0.042 |
| g_vpa_txn_count_1h | 0.04 |
| a_is_night | 0.032 |
| g_vpa_distinct_payers_24h | 0.03 |
