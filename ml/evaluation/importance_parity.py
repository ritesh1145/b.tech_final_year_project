"""
importance_parity.py - moving GraphSAGE edge importance out of /api/analyze-txn must not change what the graph view
shows.

Before: /api/analyze-txn computed edge importance inside every check and put it in graph_evidence. Now the check
leaves it out and the graph view asks GET /api/graph-importance/{txn_id} (computed on request, LRU-cached).
For EVERY test-period transaction this script compares
  reference  the old inline algorithm, written out here: evidence subgraph + edge_importance(txn_id, top=40) mapped
             onto the evidence edges (no cache, straight from ml/graph/edge_importance.py)
  route      graph_evidence of GET /api/analyze-txn/{id} with the GET /api/graph-importance/{id} answer merged in,
             as the frontend does (edges, graphsage_prob, importance_available)
  inline     graph_evidence of GET /api/analyze-txn/{id}?importance=true (the old behaviour, kept as a flag)
and fails if any field differs. It also times the routes (in-process TestClient, one request at a time).

Run:  UPI_CONFIG=config_v3.yaml python ml/evaluation/importance_parity.py      (add --limit N for a quick run)
Out:  <docs>/results_importance_parity.md
"""
import argparse
import datetime
import json
import os
os.environ.setdefault("AUTH", "off")   # experiments call the API without an account (services/auth.py)
import platform
import sys
import time

import numpy as np
import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("FEATURE_STORE_PRELOAD", "0")
os.environ.setdefault("STORAGE", "memory")
os.environ.setdefault("UPI_CONFIG", "config.yaml")
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "ml", "graph"))
os.chdir(os.path.join(ROOT, "backend"))

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from config import load_config, path, split_days  # noqa: E402
from edge_importance import edge_importance  # noqa: E402
from services import graph_service  # noqa: E402

VIEW_KEYS = ("edges", "graphsage_prob", "importance_available")


def reference(tid):
    ev = graph_service.INDEX.build(tid)
    imp = edge_importance(tid, top=40)
    lookup = {frozenset((e["source"], e["target"])): e["importance"] for e in imp["top_edges"]}
    for e in ev["edges"]:
        e["importance"] = lookup.get(frozenset((e["source"], e["target"])))
    ev["graphsage_prob"] = imp["graphsage_prob"]
    ev["importance_available"] = True
    return ev


def norm(ev):
    """JSON round trip (what the client receives), without the key that only says importance can be requested."""
    ev = json.loads(json.dumps(ev, default=str))
    ev.pop("importance_on_request", None)
    return ev


def pct(a):
    return " / ".join(f"{np.percentile(a, q):.1f}" for q in (50, 95, 99))


def main_(limit):
    if not graph_service.HAS_IMPORTANCE:
        sys.exit(f"edge importance not available: {graph_service.IMPORTANCE_ERROR}")
    client = TestClient(main.app)
    graph_service.wait_ready()
    ev_df = graph_service.EVENTS
    days = (ev_df.timestamp - ev_df.timestamp.min()).dt.days
    va_end = split_days(ev_df.timestamp)[1]
    tids = list(ev_df.index[days >= va_end])
    if limit:
        tids = tids[:limit]
    t0 = time.time()
    proc = psutil.Process()
    rss0, rss_peak = proc.memory_info().rss / 2**20, 0.0
    diff_route, diff_inline, examples = 0, 0, []
    t_check, t_cold, t_warm, t_inline = [], [], [], []
    n_imp_edges = 0
    for i, tid in enumerate(tids):
        graph_service.prepare(ev_df.loc[tid].timestamp)
        s = time.perf_counter(); r = client.get(f"/api/analyze-txn/{tid}"); t_check.append((time.perf_counter() - s) * 1e3)
        r.raise_for_status()
        ev = r.json()["graph_evidence"]
        s = time.perf_counter(); g = client.get(f"/api/graph-importance/{tid}"); t_cold.append((time.perf_counter() - s) * 1e3)
        s = time.perf_counter(); client.get(f"/api/graph-importance/{tid}"); t_warm.append((time.perf_counter() - s) * 1e3)
        g.raise_for_status()
        g = g.json()
        merged = {**ev, **{k: g[k] for k in VIEW_KEYS if k in g}}
        s = time.perf_counter(); inl = client.get(f"/api/analyze-txn/{tid}?importance=true"); t_inline.append((time.perf_counter() - s) * 1e3)
        inl = inl.json()["graph_evidence"]
        ref = norm(reference(tid))                 # after the routes, so their first-request time is really cold
        a, b = norm(merged), norm(inl)
        if a != ref:
            diff_route += 1
            if len(examples) < 5:
                examples.append((tid, "route", sorted(k for k in set(a) | set(ref) if a.get(k) != ref.get(k))))
        if b != ref:
            diff_inline += 1
            if len(examples) < 5:
                examples.append((tid, "inline", sorted(k for k in set(b) | set(ref) if b.get(k) != ref.get(k))))
        n_imp_edges += sum(e.get("importance") is not None for e in ref["edges"])
        if (i + 1) % 250 == 0:
            rss = proc.memory_info().rss / 2**20
            rss_peak = max(rss_peak, rss)
            print(f"{i + 1}/{len(tids)}  differences route {diff_route} inline {diff_inline}  memory {rss:.0f} MB  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    rss_end = proc.memory_info().rss / 2**20
    rss_peak = max(rss_peak, rss_end)
    ok = diff_route == 0 and diff_inline == 0
    md = f"""# Edge importance on request - parity and cost {"- PASS" if ok else "- FAIL"}

Script: `ml/evaluation/importance_parity.py` | data: `{load_config()["data"]["raw"]}` | run {datetime.date.today():%d %b %Y} |
{platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs, {platform.system()} {platform.release()}, Python {platform.python_version()}.

`/api/analyze-txn` no longer computes GraphSAGE edge importance; the graph view asks
`GET /api/graph-importance/{{txn_id}}` (cached, `GRAPH_IMPORTANCE_CACHE` entries, default 256).
`/api/analyze-txn/{{id}}?importance=true` still returns it inline.

| check over {len(tids):,} test-period transactions | differences |
|---|---|
| analyze-txn evidence + graph-importance route vs the old inline algorithm (edges, importance, GraphSAGE prob) | **{diff_route}** |
| analyze-txn?importance=true vs the old inline algorithm | **{diff_inline}** |

Evidence edges with an importance value: {n_imp_edges:,} (the rest are evidence edges outside the top-40 GraphSAGE edges,
`importance: null`, as before).{"" if not examples else chr(10) + chr(10) + "First differences: " + "; ".join(f"{t} ({w}): {k}" for t, w, k in examples)}

## Cost per request (in-process TestClient, one request at a time, ms p50 / p95 / p99)
Indicative only (this script also runs the reference algorithm and keeps every check in memory storage); the
latency experiment is `ml/evaluation/latency_test.py` -> `docs/results_latency.md`.
| request | p50 / p95 / p99 |
|---|---|
| GET /api/analyze-txn (no importance) | {pct(t_check)} |
| GET /api/graph-importance, first request for the transaction | {pct(t_cold)} |
| GET /api/graph-importance, repeated (cached) | {pct(t_warm)} |
| GET /api/analyze-txn?importance=true (cached importance) | {pct(t_inline)} |

Process memory: {rss0:.0f} MB after start-up, {rss_end:.0f} MB at the end, peak {rss_peak:.0f} MB (sampled every 250
transactions). Edge importance runs in one dedicated thread: run in FastAPI's request threads, the torch gradient
pass made memory grow with every request (about 0.3 MB each in a 900-request test).

The first graph-importance request for a transaction pays the GraphSAGE gradient pass (and, for a day not seen
before, building that day's graph snapshot); it runs only when someone opens the graph view, never inside a check.
"""
    out = f"{path('out', 'docs')}/results_importance_parity.md"
    open(out, "w", encoding="utf-8").write(md)
    print(md)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    main_(ap.parse_args().limit)
