# Feature parity: offline features.csv vs live Redis feature store - PASS

Script: `ml/evaluation/feature_parity.py` | config: `config.yaml` | data: `data/raw/upi_v2.csv` |
store: fakeredis (in-memory, lost on restart) | ids hashed | started from an empty store (0 old keys removed).

Every one of the 15,000 transactions was replayed in time order. For each one the live store returned the
features **before** the payment was recorded (what the API sees at check time), and each value was compared with
the offline table the models were trained on. Tolerance: relative 1e-06.

**Result: 0 mismatching values out of 210,000 (14 features x 15,000 rows).**
The 2,419 test-period rows are included.

| feature | mismatches (all rows) | mismatches (test period) | max abs difference |
|---|---|---|---|
| b_amount_vs_user_mean | 0 | 0 | 5.68e-14 |
| b_amount_vs_user_max | 0 | 0 | 2.84e-14 |
| b_hours_since_last | 0 | 0 | 5.68e-14 |
| b_txn_count_24h | 0 | 0 | 0.00e+00 |
| b_user_unique_vpas | 0 | 0 | 0.00e+00 |
| b_hour_deviation | 0 | 0 | 3.55e-15 |
| g_vpa_distinct_payers_total | 0 | 0 | 0.00e+00 |
| g_vpa_distinct_payers_24h | 0 | 0 | 0.00e+00 |
| g_vpa_txn_count_1h | 0 | 0 | 0.00e+00 |
| g_vpa_never_seen_before | 0 | 0 | 0.00e+00 |
| g_device_distinct_users | 0 | 0 | 0.00e+00 |
| g_user_is_new_vpa | 0 | 0 | 0.00e+00 |
| g_user_txn_count_10min | 0 | 0 | 0.00e+00 |
| g_user_history_len | 0 | 0 | 0.00e+00 |

## Speed of the store (fakeredis)
| step | mean ms | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|
| get_features (read, 1 pipeline) | 0.605 | 0.507 | 1.051 | 1.560 |
| update_features (write, 1 pipeline) | 0.800 | 0.667 | 1.369 | 2.034 |

With fakeredis the store runs inside the Python process, so these times leave out the network; a real Redis on the same machine adds roughly 0.1-0.3 ms per pipeline (one round trip each).
