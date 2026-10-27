"""
live_score.py - GraphSAGE score at check time from cached embeddings (guide 8.5).

The expensive part (two SAGEConv layers over the whole graph) runs in embedding_cache.py every
few minutes. A check only reads 3 embeddings (user, payee, device) from Redis and runs the
small head network: Linear(195 -> 64) -> ReLU -> Linear(64 -> 1).

Unknown node (new payee, new user or new device): zero embedding, the same thing the model saw
for transactions without a payee. For an unknown payee the caller should lean on the payee's
reputation features (backend storage.entity_risk), which are passed through in the result.

Python:  s = LiveScorer(); s.score("U0042", "rahul_12@ybl", "D0042", amount=2500, ts=datetime.now())
Bench:   python ml/graph/live_score.py --bench [--store memory]
         -> embedding refresh time, per-check latency, and a "## Live scoring" section in results_gnn.md
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embedding_cache import DIM, connect, load_model, node_keys, refresh  # noqa: E402
from train_graphsage import load  # noqa: E402
from config import path, split_days  # noqa: E402

ZERO = np.zeros(DIM, dtype="<f4")


class LiveScorer:
    def __init__(self, db=None, model=None):
        self.db = db if db is not None else connect()
        model = model or load_model()
        self.head = model.head.eval()
        self.threshold = torch.load(f"{path('out', 'models')}/graphsage.pt", weights_only=False)["threshold"]

    def _emb(self, raw):
        return (np.frombuffer(raw, dtype="<f4"), True) if raw else (ZERO, False)

    @torch.no_grad()
    def score(self, user_id, payee_vpa, device_id, amount, ts, reputation=None):
        keys = [f"emb:user:{user_id}", f"emb:vpa:{payee_vpa}" if payee_vpa else "-", f"emb:device:{device_id}"]
        (hu, ku), (hv, kv), (hd, kd) = (self._emb(r) for r in self.db.mget(keys))
        if not payee_vpa:
            hv, kv = ZERO, False
        e = np.array([np.log1p(amount) / 12, float(ts.hour < 6), float(not payee_vpa)], dtype="<f4")
        z = torch.from_numpy(np.concatenate([hu, hv, hd, e])).unsqueeze(0)
        p = float(torch.sigmoid(self.head(z)).item())
        return {"graphsage_prob": round(p, 4), "flagged": p >= self.threshold,
                "known": {"user": ku, "payee": kv, "device": kd},
                "payee_reputation": reputation if not kv else None}


def upsert_section(md_path, title, body):
    """Replace (or append) the '## title' section of a markdown file."""
    text = open(md_path, encoding="utf-8").read() if os.path.exists(md_path) else ""
    block = f"## {title}\n{body.strip()}\n"
    pat = re.compile(rf"^## {re.escape(title)}\n.*?(?=^## |\Z)", re.S | re.M)
    text = pat.sub(block + "\n", text) if pat.search(text) else text.rstrip() + "\n\n" + block
    open(md_path, "w", encoding="utf-8").write(text)


def bench(store, n_checks=2000):
    from sklearn.metrics import average_precision_score
    db = connect(store)
    df, n_nodes, sizes = load()
    model, keys = load_model(), node_keys(df, n_nodes, sizes)
    _, va_end, _ = split_days(df.timestamp)
    test_start = df.timestamp.min().normalize() + pd.Timedelta(days=va_end)

    refreshes = [refresh(db, df, n_nodes, sizes, model, keys, as_of=test_start) for _ in range(3)]
    ref = {k: np.mean([r[k] for r in refreshes]) for k in refreshes[0]}

    scorer = LiveScorer(db, model)
    te = df[df.timestamp >= test_start]
    rows = te.sample(min(n_checks, len(te)), random_state=0)
    lat, probs = [], []
    for r in rows.itertuples():
        t0 = time.perf_counter()
        out = scorer.score(r.user_id, r.receiver_vpa if isinstance(r.receiver_vpa, str) else None,
                           r.device_id, r.amount, r.timestamp)
        lat.append((time.perf_counter() - t0) * 1000)
        probs.append(out["graphsage_prob"])
    lat = np.array(lat)
    unknown = np.mean([not scorer.score(r.user_id, r.receiver_vpa, r.device_id, r.amount, r.timestamp)["known"]["payee"]
                       for r in rows[rows.receiver_vpa.notna()].head(500).itertuples()])
    ap = average_precision_score(rows.is_fraud, probs)
    body = f"""Embeddings are refreshed from the graph of all transactions before the test period
({test_start:%Y-%m-%d}) and frozen; each check reads 3 embeddings from {"Redis" if store == "redis" else "an in-memory store (Redis not running)"} and runs only the head network.

| Measurement | Value |
|---|---|
| Embedding refresh ({int(ref['nodes'])} nodes, {int(ref['edges'])} edges), mean of 3 | {ref['total_s']:.2f} s (graph {ref['graph_s']:.2f} s, GNN {ref['gnn_s']:.2f} s, write {ref['write_s']:.2f} s) |
| Per-check latency, median / p95 / p99 ({len(lat)} checks) | {np.median(lat):.2f} / {np.percentile(lat, 95):.2f} / {np.percentile(lat, 99):.2f} ms (target < 10 ms) |
| Test payees not in the cache (zero embedding) | {unknown:.1%} |
| PR-AUC of live scores on these test checks | {ap:.3f} (embeddings frozen at test start, so no daily refresh) |
"""
    print(body)
    upsert_section(f"{path('out', 'docs')}/results_gnn.md", "Live scoring with cached embeddings (8.5)", body)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--store", choices=["redis", "memory"], default="redis")
    a = ap.parse_args()
    if a.bench:
        bench(a.store)
