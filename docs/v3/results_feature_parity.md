# Feature parity: offline features.csv vs live Redis feature store - PASS

Script: `ml/evaluation/feature_parity.py` | config: `config_v3.yaml` | data: `data/raw/upi_v3.csv` |
store: fakeredis (in-memory, lost on restart) | ids hashed | started from an empty store (0 old keys removed).

Every one of the 30,000 transactions was replayed in time order. For each one the live store returned the
features **before** the payment was recorded (what the API sees at check time), and each value was compared with
the offline table the models were trained on. Tolerance: relative 1e-06.

**Result: 0 mismatching values out of 450,000 (15 features x 30,000 rows).**
The 4,998 test-period rows are included.

| feature | mismatches (all rows) | mismatches (test period) | max abs difference |
|---|---|---|---|
| b_amount_vs_user_mean | 0 | 0 | 1.82e-12 |
| b_amount_vs_user_max | 0 | 0 | 1.82e-12 |
| b_hours_since_last | 0 | 0 | 2.27e-13 |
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
| g_vpa_out_txn_24h | 0 | 0 | 0.00e+00 |

## Speed of the store (fakeredis)
| step | mean ms | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|
| get_features (read, 1 pipeline) | 1.471 | 1.010 | 2.814 | 5.314 |
| update_features (write, 1 pipeline) | 2.051 | 1.385 | 4.059 | 7.986 |

With fakeredis the store runs inside the Python process, so these times leave out the network; a real Redis on the same machine adds roughly 0.1-0.3 ms per pipeline (one round trip each).
