# Live feature store (Phase 3)

The models use 14 history and graph features (15 on v3) that the offline scripts compute by replaying the whole
dataset (`ml/features/build_features.py` group B, `ml/graph/graph_features.py`). A live check cannot replay the
history, so the same features are kept as running state in Redis.

| File | Role |
|---|---|
| `ml/features/live_features.py` | `LiveFeatureStore`: `get_features(txn)` before the payment is recorded, `update_features(txn)` after; CLI loads the dataset history |
| `backend/services/features.py` | API wrapper: hashed keys (`storage.hash_id`), `get_features`, `update_features`, `check_and_record`, `load_history` |
| `ml/evaluation/feature_parity.py` | parity test against the offline `features.csv` |

## Run
```
docker compose up -d redis                                   # Redis on 6379 (else an in-memory fakeredis is used)
python ml/evaluation/feature_parity.py --hash                # v2
UPI_CONFIG=config_v3.yaml python ml/evaluation/feature_parity.py --hash   # v3
```
`REDIS_URL` picks the server (default `redis://localhost:6379/0`). Use another db number (e.g. `/1`) for the
parity test if the API's store should not be wiped: the test starts from an empty store.

## Keys (prefix `feat:`; Pareekshit's embedding cache uses `emb:`)
| Key | Type | Features |
|---|---|---|
| `feat:user:<u>` | hash: n, sum_amt, max_amt, sum_hour, last_ts | b_amount_vs_user_mean / max, b_hours_since_last, b_hour_deviation, g_user_history_len |
| `feat:user:<u>:ts` | sorted set, last 24 h | b_txn_count_24h, g_user_txn_count_10min |
| `feat:user:<u>:payees` | set | b_user_unique_vpas, g_user_is_new_vpa |
| `feat:vpa:<v>:payers` | set | g_vpa_distinct_payers_total, g_vpa_never_seen_before |
| `feat:vpa:<v>:recent` | sorted set, last 24 h | g_vpa_distinct_payers_24h, g_vpa_txn_count_1h |
| `feat:dev:<d>:users` | set | g_device_distinct_users |
| `feat:acct:<v>:out` | sorted set, last 24 h (v3) | g_vpa_out_txn_24h |

Each check is one read pipeline and one write pipeline. Sorted sets are trimmed to 24 h on every write, so memory
does not grow with time (except the "ever" sets: payees, payers, device users).

## Result
Parity test (every transaction replayed in time order, features read before each payment is recorded):
**0 mismatches** - v2: 210,000 values (14 features x 15,000 rows), v3: 450,000 values (15 x 30,000).
See `docs/results_feature_parity.md` and `docs/v3/results_feature_parity.md`.
Read 0.5 ms median / 1.1 ms p95, write 0.7 / 1.4 ms (in-memory store; a real Redis adds one network round trip
per pipeline). On a real Redis 7.4 server (Docker on the same laptop, 11 Dec 2026, v3): again 0 mismatches of
450,000; read 0.74 ms median / 1.10 ms p95, write 0.78 / 1.14 ms (`docs/v3/results_feature_parity_real.md`).

## Used by
`POST /api/precheck` reads these features for every pre-payment check and records the attempt; see `docs/precheck.md`
(end-to-end check through the real endpoint: 0 mismatches on v2 and v3). At startup the API loads the dataset history
into the store in the background.
