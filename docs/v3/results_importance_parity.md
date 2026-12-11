# Edge importance on request - parity and cost - PASS

Script: `ml/evaluation/importance_parity.py` | data: `data/raw/upi_v3.csv` | run 11 Dec 2026 |
Intel64 Family 6 Model 78 Stepping 3, GenuineIntel, 4 logical CPUs, Windows 10, Python 3.12.10.

`/api/analyze-txn` no longer computes GraphSAGE edge importance; the graph view asks
`GET /api/graph-importance/{txn_id}` (cached, `GRAPH_IMPORTANCE_CACHE` entries, default 256).
`/api/analyze-txn/{id}?importance=true` still returns it inline.

| check over 4,998 test-period transactions | differences |
|---|---|
| analyze-txn evidence + graph-importance route vs the old inline algorithm (edges, importance, GraphSAGE prob) | **0** |
| analyze-txn?importance=true vs the old inline algorithm | **0** |

Evidence edges with an importance value: 40,342 (the rest are evidence edges outside the top-40 GraphSAGE edges,
`importance: null`, as before).

## Cost per request (in-process TestClient, one request at a time, ms p50 / p95 / p99)
Indicative only, and inflated in this run: GraphSAGE training (Experiment F, tuning) ran on the same 4-CPU laptop at
the same time. The latency experiment on an idle machine is `docs/results_latency.md` (11 Dec 2026, Aditi):
`/api/analyze-txn` client p95 26.1 ms, graph importance first request p95 322 ms, cached p95 2.0 ms.
| request | p50 / p95 / p99 |
|---|---|
| GET /api/analyze-txn (no importance) | 138.6 / 211.8 / 236.7 |
| GET /api/graph-importance, first request for the transaction | 116.9 / 209.0 / 621.3 |
| GET /api/graph-importance, repeated (cached) | 15.0 / 22.4 / 29.0 |
| GET /api/analyze-txn?importance=true (cached importance) | 134.2 / 203.3 / 227.0 |

Process memory: 600 MB after start-up, 619 MB at the end, peak 729 MB (sampled every 250
transactions). Edge importance runs in one dedicated thread: run in FastAPI's request threads, the torch gradient
pass made memory grow with every request (about 0.3 MB each in a 900-request test).

The first graph-importance request for a transaction pays the GraphSAGE gradient pass (and, for a day not seen
before, building that day's graph snapshot); it runs only when someone opens the graph view, never inside a check.
