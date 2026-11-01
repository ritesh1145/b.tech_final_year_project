# Precheck model (xgb-precheck-v1) - used by POST /api/precheck

Train days 0-119 | validation 120-149 | test 150-179. Trained on payments only (18,139 train / 4,450 validation /
4,496 test rows, 7.2% fraud in test). Mean ± std over seeds [42, 43, 44].

**Features (31)** - only what is known before paying, no SMS: `a_amount`, `a_log_amount`, `a_hour`, `a_dow`, `a_is_night`, `a_vpa_scam_word`, `a_app_GPay`, `a_app_PhonePe`, `a_app_Paytm`, `a_app_BHIM`, `a_app_AmazonPay`, `a_app_Cred`, `a_channel_qr`, `a_channel_link`, `a_channel_collect`, `a_channel_manual`, `b_amount_vs_user_mean`, `b_amount_vs_user_max`, `b_hours_since_last`, `b_txn_count_24h`, `b_user_unique_vpas`, `b_hour_deviation`, `g_vpa_distinct_payers_total`, `g_vpa_distinct_payers_24h`, `g_vpa_txn_count_1h`, `g_vpa_never_seen_before`, `g_device_distinct_users`, `g_user_is_new_vpa`, `g_user_txn_count_10min`, `g_user_history_len`, `g_vpa_out_txn_24h`.
The history (b_) and graph (g_) features come from the live Redis feature store at check time
(`ml/features/live_features.py`); `ml/evaluation/feature_parity.py` shows they equal the offline values.

**Calibration and thresholds (validation days, seed 42 model):** isotonic regression; Medium >= 0.019
(recall still >= 0.9), High >= 0.188 (precision reaches 0.8).

## Test metrics (calibrated scores)
| PR-AUC | ROC-AUC | Precision at High | Recall at High | F1 at High | Recall at Medium | Share of checks >= Medium |
|---|---|---|---|---|---|---|
| 0.696 ± 0.003 | 0.848 ± 0.003 | 0.843 ± 0.039 | 0.645 ± 0.009 | 0.730 ± 0.009 | 0.911 ± 0.027 | 0.697 ± 0.057 |

For comparison, the full A+B+C model (it also uses the SMS, so it can only run after the SMS arrives) reaches
PR-AUC 0.720 on the same test payments (seed 42). The gap is the price of checking before the SMS exists.

## Risk bands on the test payments (seed 42; rows = band, columns = is_fraud)
| band | legit | fraud |
|---|---|---|
| Low | 1353 | 27 |
| Medium | 2795 | 91 |
| High | 25 | 205 |

Model + calibration time per check: 0.91 ms (one row, float32 array, 1 thread).

## Fraud-type classifier (cat_precheck.joblib)
Trained on fraud payments from the train + validation days (1,156 rows, 9 types: C1, C2, C3, C4, C5, C6, C7, C8, C9);
macro-F1 on the 239 test-period fraud payments: 0.920 (model alone, before rules and SHAP fallback).
