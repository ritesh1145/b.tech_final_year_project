# Baseline results (time-based split)

Train: days 0-119 (20077 rows, 7.5% fraud) | Validation: days 120-149 (4925) | Test: days 150-179 (4998, 7.5% fraud).
Mean ± std over 3 seeds. Threshold chosen on validation, applied unchanged to test. Primary metric: PR-AUC.

## 1. Model comparison (features A+B+C)
| Experiment | PR_AUC | ROC_AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| LogReg | 0.671 ± 0.000 | 0.854 ± 0.000 | 0.871 ± 0.000 | 0.523 ± 0.000 | 0.653 ± 0.000 |
| RandomForest | 0.745 ± 0.003 | 0.877 ± 0.002 | 0.910 ± 0.001 | 0.663 ± 0.006 | 0.767 ± 0.003 |
| XGBoost | 0.736 ± 0.004 | 0.850 ± 0.002 | 0.911 ± 0.018 | 0.652 ± 0.006 | 0.760 ± 0.003 |
| LightGBM | 0.737 ± 0.002 | 0.861 ± 0.002 | 0.904 ± 0.017 | 0.652 ± 0.011 | 0.758 ± 0.007 |

## 2. Feature-group ablation (XGBoost)
| Experiment | PR_AUC | ROC_AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| XGBoost / A (SMS only) | 0.629 ± 0.000 | 0.817 ± 0.002 | 0.878 ± 0.014 | 0.492 ± 0.007 | 0.630 ± 0.002 |
| XGBoost / A+B (+history) | 0.693 ± 0.002 | 0.841 ± 0.001 | 0.867 ± 0.019 | 0.587 ± 0.010 | 0.700 ± 0.008 |
| XGBoost / A+B+C (+graph) | 0.736 ± 0.004 | 0.850 ± 0.002 | 0.911 ± 0.018 | 0.652 ± 0.006 | 0.760 ± 0.003 |

## 3. Imbalance handling (XGBoost, A+B+C)
| Experiment | PR_AUC | ROC_AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| No weighting | 0.743 ± 0.002 | 0.856 ± 0.002 | 0.924 ± 0.026 | 0.650 ± 0.014 | 0.762 ± 0.007 |
| scale_pos_weight | 0.736 ± 0.004 | 0.850 ± 0.002 | 0.911 ± 0.018 | 0.652 ± 0.006 | 0.760 ± 0.003 |
| SMOTE (train only) | 0.714 ± 0.002 | 0.840 ± 0.002 | 0.890 ± 0.026 | 0.629 ± 0.007 | 0.737 ± 0.005 |

## 4. Final XGBoost (seed 42): recall by fraud scenario on the test set
Threshold 0.622 | false positives on test: 25 legit transactions flagged | single-row latency: 14.28 ms
| fraud_scenario | n_test_frauds | recall |
|---|---|---|
| Fake Payment Proof | 14 | 0.929 |
| Investment Scam | 5 | 0.4 |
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
| Mule Fan-In | 62 | 0.952 |
| Mule Forwarding | 21 | 0.952 |
| Mule Ring | 10 | 0.9 |
| Phishing | 42 | 0.976 |
| Probe Then Drain | 18 | 1.0 |
| QR Swap | 8 | 0.125 |
| Rapid Burst | 32 | 0.625 |
| Shared-Device Ring | 48 | 0.958 |
| Stealth Fraud | 22 | 0.636 |

## 5. Top-10 XGBoost features (gain importance)
| feature | importance |
|---|---|
| g_user_txn_count_10min | 0.077 |
| g_vpa_txn_count_1h | 0.066 |
| g_vpa_distinct_payers_total | 0.062 |
| a_amount | 0.06 |
| a_has_pin_word | 0.048 |
| a_urgency | 0.042 |
| a_sender_numeric | 0.041 |
| a_log_amount | 0.041 |
| g_device_distinct_users | 0.034 |
| g_vpa_distinct_payers_24h | 0.032 |
