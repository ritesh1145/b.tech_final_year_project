# Dashboard replays: fused share before and after the test-period embedding cache

Script: `ml/evaluation/replay_fusion.py` | data: `data/raw/upi_v3.csv` | run 11 Dec 2026 |
Intel64 Family 6 Model 78 Stepping 3, GenuineIntel, 4 logical CPUs, Windows 10, Python 3.12.10.

The API is started in a fresh process for each row (in-process TestClient, `STORAGE=memory`, no feature-store
preload). Right after start-up, 300 random test-period transactions (seed 0) are replayed one at a time through
`GET /api/analyze-txn`, without waiting for any day's embeddings ("fused" = answered with the XGBoost + GraphSAGE
score; the rest fell back to XGBoost alone).

| settings | cache days | live score ready ("now") | test-period days prepared | days cached | embedding cache | process memory | replays fused |
|---|---|---|---|---|---|---|---|
| before: 8-day cache, nothing prepared ahead | 8 | 26.0 s | not prepared | 1 | 1.1 MB | 555 MB | **76/300 (25%)** |
| after: test period prepared at start-up, cache = test period + now | 30 | 31.3 s | 35.1 s (30 days in 13.1 s, background) | 31 | 34.6 MB | 598 MB | **300/300 (100%)** |

Fallback reasons before: {'graph embeddings for this day not ready yet': 224, 'live: graph score slower than 50 ms': 2}; after: none.
One day of embeddings is 1.12 MB, so the whole test period costs about 35 MB.
Times are from process start (imports, models, raw data, evidence index included); the test-period days are
prepared in a background thread after "now", so checks are served meanwhile (a replay of a day not ready yet falls
back for that one request, as before).

**Live checks unchanged:** the GraphSAGE probability of the same 300 payments scored at "now" is identical in
both runs for 298 of the 298 payments scored in both runs (fallbacks to XGBoost alone: 2 before,
0 after; a fallback means the graph score missed its time budget or day, not a different value). "Now" is prepared first and pinned in the cache,
so test-period days never evict it.

Settings: `GRAPH_CACHE_DAYS` (default: number of test-period days; "now" is pinned on top),
`GRAPH_PREPARE_TEST=0` to skip the start-up preparation (e.g. a phone-only server). `/api/health` -> `graph_score`
shows `days_cached`, `cache_mb` and `test_days_prepared_in_s`.
