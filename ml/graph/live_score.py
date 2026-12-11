"""
live_score.py - GraphSAGE score at check time from cached embeddings (guide 8.5).

The expensive part (two SAGEConv layers over the whole graph) runs in embedding_cache.py every
few minutes. A check only reads 3 embeddings (user, payee, device) from Redis and runs the
small head network: Linear(195 -> 64) -> ReLU -> Linear(64 -> 1).

Unknown node (new payee, new user or new device): the embedding of a node of that type with no edges yet.
That is exactly what the trained model computes for a node that has not appeared in the graph before the
transaction's day, so a live score for a never-seen payee equals the offline score. A transaction without a
payee gets a zero payee vector, as in training. For an unknown payee the caller should also lean on the payee's
reputation (backend storage.entity_risk), which is passed through in the result.

Two ways to use it:
  LiveScorer   embeddings from Redis, refreshed by embedding_cache.py (a separate job)
  GraphScorer  in-process for the API (backend/services/graph_service.py): the embeddings of the graph before
               a day are computed once per day and cached; a check then runs only the head network (~0.3 ms).
               Replaying a dataset transaction gives the same probability as gnn_preds.csv (graphsage.pt).

Python:  s = LiveScorer(); s.score("U0042", "rahul_12@ybl", "D0042", amount=2500, ts=datetime.now())
         g = GraphScorer(); g.prepare(ts); g.score("U0042", "rahul_12@ybl", "D0042", 2500, ts)
Bench:   python ml/graph/live_score.py --bench [--store memory]
         -> embedding refresh time, per-check latency, and a "## Live scoring" section in results_gnn.md
"""
import argparse
import os
import re
import sys
import threading
import time
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embedding_cache import DIM, connect, embed, load_model, node_keys, refresh  # noqa: E402
from train_graphsage import load, snapshot  # noqa: E402
from config import path, split_days  # noqa: E402

ZERO = np.zeros(DIM, dtype="<f4")


@torch.no_grad()
def type_defaults(model):
    """Embedding of a user, VPA and device node with no edges (only the node-type one-hot is set)."""
    x = torch.zeros((3, 7))
    x[0, 0], x[1, 1], x[2, 2] = 1, 1, 1
    h = embed(model, x, torch.zeros((2, 0), dtype=torch.long)).numpy().astype("<f4")
    return {"user": h[0], "vpa": h[1], "device": h[2]}


def edge_attrs(amount, ts, has_payee):
    """The 3 transaction attributes the head network sees (train_graphsage.day_tensors)."""
    return np.array([np.log1p(amount) / 12, float(ts.hour < 6), float(not has_payee)], dtype="<f4")


class LiveScorer:
    def __init__(self, db=None, model=None):
        self.db = db if db is not None else connect()
        model = model or load_model()
        self.head = model.head.eval()
        self.default = type_defaults(model)
        self.threshold = torch.load(f"{path('out', 'models')}/graphsage.pt", weights_only=False)["threshold"]

    def _emb(self, raw, kind):
        return (np.frombuffer(raw, dtype="<f4"), True) if raw else (self.default[kind], False)

    @torch.no_grad()
    def score(self, user_id, payee_vpa, device_id, amount, ts, reputation=None):
        keys = [f"emb:user:{user_id}", f"emb:vpa:{payee_vpa}" if payee_vpa else "-", f"emb:device:{device_id}"]
        (hu, ku), (hv, kv), (hd, kd) = (self._emb(r, k) for r, k in zip(self.db.mget(keys), ("user", "vpa", "device")))
        if not payee_vpa:
            hv, kv = np.zeros_like(hu), False
        e = edge_attrs(amount, ts, bool(payee_vpa))
        z = torch.from_numpy(np.concatenate([hu, hv, hd, e])).unsqueeze(0)
        p = float(torch.sigmoid(self.head(z)).item())
        return {"graphsage_prob": round(p, 4), "flagged": p >= self.threshold,
                "known": {"user": ku, "payee": kv, "device": kd},
                "payee_reputation": reputation if not kv else None}


class GraphScorer:
    """In-process GraphSAGE score with the same snapshot rule as training: a check at time ts sees the graph of
    all transactions on days before ts's day (days counted from the first transaction, as in train_graphsage).
    A time after the data uses the whole history. Embeddings are cached per day: the last `keep` days used, plus the
    days in `pinned` (e.g. "now"), which are never evicted. The cache only decides what is kept, never the values:
    a day's embeddings are the same whenever they are computed."""

    def __init__(self, raw=None, model=None, keep=8):
        self.df, self.n_nodes, self.sizes = load(raw) if raw else load()
        self.model = model or load_model()
        self.head = self.model.head.eval()
        self.default = type_defaults(self.model)
        df = self.df
        self.idx = {"user": dict(zip(df.user_id, df.u)), "device": dict(zip(df.device_id, df.d)),
                    "vpa": dict(zip(df.receiver_vpa[df.v >= 0], df.v[df.v >= 0]))}
        if "user_vpa" in df:
            self.idx["vpa"].update(zip(df.user_vpa, df.own))
        self.t0 = df.timestamp.min()
        self.n_days = int(df.day.max()) + 1
        self.keep, self.cache, self.lock, self.pinned = keep, OrderedDict(), threading.Lock(), set()

    def day(self, ts):
        """Snapshot day for a check at ts: edges from days < this day are visible."""
        return int(min(max((pd.Timestamp(ts) - self.t0).days, 0), self.n_days))

    def ready(self, ts):
        return self.day(ts) in self.cache

    def prepare(self, ts):
        """Computes and caches the embeddings for ts's day (~0.2 s on v2, ~0.5 s on v3). Returns seconds taken."""
        d = self.day(ts)
        with self.lock:
            if d in self.cache:
                self.cache.move_to_end(d)
                return 0.0
        t = time.perf_counter()
        x, ei = snapshot(self.df, self.n_nodes, self.sizes, d, getattr(self.model, "max_nb", None))
        h = embed(self.model, x, ei).numpy().astype("<f4")
        with self.lock:
            self.cache[d] = h
            while len(self.cache) > self.keep + len(self.pinned & set(self.cache)):
                old = next(k for k in self.cache if k not in self.pinned)
                del self.cache[old]
        return time.perf_counter() - t

    def pin(self, ts):
        """Never evict ts's day (e.g. the current day used by live checks)."""
        self.pinned.add(self.day(ts))

    def cache_bytes(self):
        return int(sum(h.nbytes for h in self.cache.values()))

    def _node(self, h, kind, key):
        i = self.idx[kind].get(key)
        return (h[i], True) if i is not None else (self.default[kind], False)

    @torch.no_grad()
    def score(self, user_id, payee_vpa, device_id, amount, ts):
        """GraphSAGE fraud probability, or None if ts's day is not prepared yet (call prepare first)."""
        h = self.cache.get(self.day(ts))
        if h is None:
            return None
        hu, ku = self._node(h, "user", user_id)
        hv, kv = self._node(h, "vpa", payee_vpa) if payee_vpa else (np.zeros(h.shape[1], dtype="<f4"), False)
        hd, kd = self._node(h, "device", device_id)
        z = torch.from_numpy(np.concatenate([hu, hv, hd, edge_attrs(amount, ts, bool(payee_vpa))])).unsqueeze(0)
        return {"graphsage_prob": float(torch.sigmoid(self.head(z)).item()),
                "known": {"user": ku, "payee": kv, "device": kd}}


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
