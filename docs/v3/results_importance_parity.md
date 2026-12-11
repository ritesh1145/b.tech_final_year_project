# Edge importance on request - parity and cost - PASS

Script: `ml/evaluation/importance_parity.py` | data: `data/raw/upi_v3.csv` | run 11 Dec 2026 |
Intel64 Family 6 Model 78 Stepping 3, GenuineIntel, 4 logical CPUs, Windows 10, Python 3.12.10.

`/api/analyze-txn` no longer computes GraphSAGE edge importance; the graph view asks
`GET /api/graph-importance/{txn_id}` (cached, `GRAPH_IMPORTANCE_CACHE` entries, default 256).
`/api/analyze-txn/{id}?importance=true` still returns it inline.

| check over 30 test-period transactions | differences |
|---|---|
| analyze-txn evidence + graph-importance route vs the old inline algorithm (edges, importance, GraphSAGE prob) | **0** |
| analyze-txn?importance=true vs the old inline algorithm | **0** |

Evidence edges with an importance value: 240 (the rest are evidence edges outside the top-40 GraphSAGE edges,
`importance: null`, as before).

## Cost per request (in-process TestClient, one request at a time, ms p50 / p95 / p99)
| request | p50 / p95 / p99 |
|---|---|
| GET /api/analyze-txn (no importance) | 51.7 / 65.4 / 210.2 |
| GET /api/graph-importance, first request for the transaction | 162.8 / 747.1 / 1460.4 |
| GET /api/graph-importance, repeated (cached) | 16.6 / 30.4 / 85.4 |
| GET /api/analyze-txn?importance=true (cached importance) | 52.7 / 78.4 / 187.6 |

The first graph-importance request for a transaction pays the GraphSAGE gradient pass (and, for a day not seen
before, building that day's graph snapshot); it runs only when someone opens the graph view, never inside a check.
