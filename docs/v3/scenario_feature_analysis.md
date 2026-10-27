# Graph features by scenario (mean value)

| fraud_scenario | n_rows | g_vpa_distinct_payers_total | g_vpa_distinct_payers_24h | g_vpa_txn_count_1h | g_vpa_never_seen_before | g_device_distinct_users | g_user_is_new_vpa | g_user_txn_count_10min | g_user_history_len | g_vpa_out_txn_24h |
|---|---|---|---|---|---|---|---|---|---|---|
| Fake Payment Proof | 99.0 | 2.22 | 0.54 | 0.41 | 0.2 | 1.1 | 0.63 | 0.1 | 15.77 | 0.0 |
| Investment Scam | 102.0 | 3.8 | 0.55 | 0.01 | 0.03 | 1.05 | 0.16 | 0.0 | 9.83 | 0.0 |
| Legit Bill Reminder | 886.0 | 173.92 | 2.97 | 0.19 | 0.0 | 1.06 | 0.81 | 0.0 | 17.05 | 0.0 |
| Legit Collect Request | 524.0 | 180.2 | 3.19 | 0.19 | 0.0 | 1.04 | 0.79 | 0.01 | 17.7 | 0.0 |
| Legit Credit | 753.0 | 1.63 | 0.03 | 0.0 | 0.26 | 1.06 | 0.68 | 0.0 | 17.82 | 0.1 |
| Legit Family Fan-Out | 1156.0 | 1.51 | 0.03 | 0.0 | 0.26 | 1.07 | 0.73 | 0.87 | 19.76 | 0.07 |
| Legit High-Value Transfer | 934.0 | 130.79 | 2.75 | 0.16 | 0.07 | 1.06 | 0.39 | 0.01 | 18.88 | 0.04 |
| Legit Late-Night Food | 1080.0 | 313.94 | 6.61 | 0.42 | 0.0 | 1.07 | 0.67 | 0.0 | 18.56 | 0.0 |
| Legit New Merchant | 3025.0 | 174.65 | 3.92 | 0.22 | 0.01 | 1.06 | 0.81 | 0.0 | 18.45 | 0.0 |
| Legit New P2P | 1889.0 | 1.4 | 0.03 | 0.0 | 0.34 | 1.06 | 1.0 | 0.01 | 18.38 | 0.09 |
| Legit Refund Credit | 732.0 | 65.22 | 0.79 | 0.04 | 0.01 | 1.06 | 0.92 | 0.0 | 18.44 | 0.0 |
| Legit Regular Payment | 17056.0 | 139.22 | 3.04 | 0.18 | 0.05 | 1.06 | 0.33 | 0.0 | 18.43 | 0.02 |
| Legit Salary Credit | 292.0 | 34.49 | 0.39 | 0.03 | 0.01 | 1.08 | 0.92 | 0.0 | 20.05 | 0.0 |
| Mule Fan-In | 282.0 | 6.4 | 3.77 | 1.05 | 0.05 | 1.06 | 1.0 | 0.0 | 17.13 | 0.0 |
| Mule Forwarding | 213.0 | 1.08 | 0.71 | 0.49 | 0.25 | 1.91 | 0.47 | 0.42 | 3.04 | 0.22 |
| Mule Ring | 108.0 | 2.36 | 1.28 | 0.54 | 0.2 | 1.06 | 1.0 | 0.0 | 11.7 | 1.65 |
| Phishing | 198.0 | 0.34 | 0.04 | 0.0 | 0.09 | 1.1 | 0.21 | 0.01 | 15.94 | 0.0 |
| Probe Then Drain | 116.0 | 2.24 | 0.71 | 0.5 | 0.13 | 1.03 | 0.5 | 0.09 | 13.72 | 0.0 |
| QR Swap | 99.0 | 3.03 | 0.56 | 0.05 | 0.07 | 1.03 | 1.0 | 0.0 | 12.34 | 0.0 |
| Rapid Burst | 169.0 | 2.76 | 0.94 | 1.44 | 0.1 | 1.09 | 0.35 | 2.33 | 14.83 | 0.0 |
| Shared-Device Ring | 155.0 | 1.85 | 0.39 | 0.04 | 0.29 | 3.03 | 0.96 | 0.0 | 16.55 | 0.0 |
| Stealth Fraud | 132.0 | 1.97 | 0.3 | 0.03 | 0.33 | 1.06 | 1.0 | 0.0 | 16.46 | 0.0 |

Reading: each fraud pattern lights up a different feature, so no single
feature separates fraud from legit; the model must combine them.
