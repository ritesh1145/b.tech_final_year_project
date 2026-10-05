# Graph features by scenario (mean value)

| fraud_scenario | n_rows | g_vpa_distinct_payers_total | g_vpa_distinct_payers_24h | g_vpa_txn_count_1h | g_vpa_never_seen_before | g_device_distinct_users | g_user_is_new_vpa | g_user_txn_count_10min | g_user_history_len |
|---|---|---|---|---|---|---|---|---|---|
| Legit Bill Reminder | 395.0 | 80.8 | 2.97 | 0.18 | 0.0 | 1.09 | 0.78 | 0.01 | 22.71 |
| Legit High-Value Transfer | 688.0 | 88.58 | 5.05 | 0.37 | 0.08 | 1.08 | 0.35 | 0.01 | 22.11 |
| Legit New Merchant | 1857.0 | 146.93 | 8.81 | 0.55 | 0.0 | 1.08 | 0.6 | 0.01 | 22.43 |
| Legit New P2P | 1059.0 | 1.36 | 0.05 | 0.0 | 0.3 | 1.09 | 0.99 | 0.01 | 23.47 |
| Legit Regular Payment | 9480.0 | 89.68 | 5.29 | 0.35 | 0.04 | 1.08 | 0.21 | 0.01 | 22.69 |
| Mule Fan-In | 427.0 | 16.18 | 4.22 | 1.25 | 0.01 | 1.08 | 0.96 | 0.0 | 17.72 |
| Phishing | 300.0 | 4.23 | 0.07 | 0.0 | 0.01 | 1.08 | 0.29 | 0.0 | 18.39 |
| Probe Then Drain | 150.0 | 14.04 | 1.09 | 0.57 | 0.03 | 1.12 | 0.48 | 0.15 | 17.95 |
| Rapid Burst | 215.0 | 13.1 | 0.78 | 1.51 | 0.03 | 1.07 | 0.3 | 2.58 | 19.84 |
| Shared-Device Ring | 219.0 | 13.83 | 0.24 | 0.01 | 0.01 | 3.36 | 0.94 | 0.0 | 21.12 |
| Stealth Fraud | 210.0 | 12.68 | 0.4 | 0.02 | 0.09 | 1.1 | 0.97 | 0.01 | 18.11 |

Reading: each fraud pattern lights up a different feature, so no single
feature separates fraud from legit; the model must combine them.
