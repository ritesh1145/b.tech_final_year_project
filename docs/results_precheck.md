# Precheck model (xgb-precheck-v2) - used by POST /api/precheck

Train days 0-59 | validation 60-74 | test 75-89. Trained on payments only (9,880 train / 2,513 validation /
2,390 test rows, 7.9% fraud in test). Mean ± std over seeds [42, 43, 44, 45, 46].

**Features (26)** - only what is known before paying, no SMS: `a_amount`, `a_log_amount`, `a_hour`, `a_dow`, `a_is_night`, `a_vpa_scam_word`, `a_app_GPay`, `a_app_PhonePe`, `a_app_Paytm`, `a_app_BHIM`, `a_app_AmazonPay`, `a_app_Cred`, `b_amount_vs_user_mean`, `b_amount_vs_user_max`, `b_hours_since_last`, `b_txn_count_24h`, `b_user_unique_vpas`, `b_hour_deviation`, `g_vpa_distinct_payers_total`, `g_vpa_distinct_payers_24h`, `g_vpa_txn_count_1h`, `g_vpa_never_seen_before`, `g_device_distinct_users`, `g_user_is_new_vpa`, `g_user_txn_count_10min`, `g_user_history_len`.
The history (b_) and graph (g_) features come from the live Redis feature store at check time
(`ml/features/live_features.py`); `ml/evaluation/feature_parity.py` shows they equal the offline values.

**XGBoost settings (config xgb.precheck):** n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8.

**Calibration and thresholds (validation days, seed 42 model):** isotonic regression, then the rule in
`ml/risk.py`: High >= 0.083 (validation precision reaches 0.8); Medium >= 0.083
(validation recall still >= 0.9, capped so at most 10% of validation payments are Medium or higher). The alert budget does not bind on this data (the recall rule already flags few enough payments). Medium and High are equal here: at the score where precision reaches the target, recall is already above the Medium target, so there is no separate Medium band on this data.

## Test metrics (calibrated scores)
| PR-AUC | ROC-AUC | Precision at High | Recall at High | F1 at High | Precision at Medium | Recall at Medium | Share of checks >= Medium |
|---|---|---|---|---|---|---|---|
| 0.973 ± 0.004 | 0.998 ± 0.000 | 0.822 ± 0.017 | 0.978 ± 0.004 | 0.893 ± 0.009 | 0.822 ± 0.017 | 0.978 ± 0.004 | 0.094 ± 0.002 |

With the guide's recall rule only (no alert budget): recall at Medium 0.978 ± 0.004, share of checks
>= Medium 0.094 ± 0.002.

For comparison, the full A+B+C model (it also uses the SMS, so it can only run after the SMS arrives) reaches
PR-AUC 0.992 on the same test payments (seed 42). The gap is the price of checking before the SMS exists.

## Risk bands on the test payments (seed 42; rows = band, columns = is_fraud)
| band | legit | fraud |
|---|---|---|
| Low | 2159 | 4 |
| Medium | 0 | 0 |
| High | 43 | 184 |

Model + calibration time per check: 1.45 ms (one row, float32 array, 1 thread).

## Fraud-type classifier (cat_precheck.joblib)
Trained on fraud payments from the train + validation days (1,107 rows, 6 types: C1, C3, C4, C6, C8, C9);
macro-F1 on the 188 test-period fraud payments: 0.766 (model alone, before rules and SHAP fallback).
