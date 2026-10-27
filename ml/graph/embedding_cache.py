"""
embedding_cache.py - recompute every node embedding from the current graph and store it in Redis
(guide 8.5). The live check then only runs the small head network (see live_score.py).

Keys (agree with Ritesh's Redis feature store before changing them):
  emb:user:<user_id>    emb:vpa:<vpa>    emb:device:<device_id>   -> 64 x float32 bytes (little-endian)
  emb:version   -> "<UTC time of refresh>|<as-of timestamp of the graph>"
  emb:dim       -> "64"
A refresh writes all keys in one pipeline, then sets emb:version last, so readers can tell which
refresh they read.

"Current graph" = every transaction before --as-of (default: after the last row), built with the
same snapshot code as training, so no label and no future edge is ever used.

Run once:          python ml/graph/embedding_cache.py --once
Every 5 minutes:   python ml/graph/embedding_cache.py --every 300
Without Redis:     python ml/graph/embedding_cache.py --once --store memory   (timing only)
Start Redis first: docker compose up -d redis
"""
import argparse
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_graphsage import GraphSAGEClassifier, load, snapshot  # noqa: E402
from config import path  # noqa: E402

DIM = 64


class MemoryStore(dict):
    """Stand-in for Redis (same get/mget/pipeline calls) for timing runs without a server."""
    def pipeline(self, transaction=False):
        return self

    def set(self, k, v):
        self[k] = v if isinstance(v, bytes) else str(v).encode()

    def mset(self, mapping):
        for k, v in mapping.items():
            self.set(k, v)

    def mget(self, keys):
        return [self.get(k) for k in keys]

    def execute(self):
        return []


def connect(store="redis", url=None):
    if store == "memory":
        return MemoryStore()
    import redis
    r = redis.Redis.from_url(url or os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    r.ping()
    return r


def node_keys(df, n_nodes, sizes):
    """Redis key for every node index."""
    U, V, _ = sizes
    keys = np.empty(n_nodes, dtype=object)
    keys[df.u.values] = "emb:user:" + df.user_id.values.astype(str)
    vp = df[df.v >= 0]
    keys[vp.v.values] = "emb:vpa:" + vp.receiver_vpa.values.astype(str)
    if "user_vpa" in df:
        keys[df.own.values] = "emb:vpa:" + df.user_vpa.values.astype(str)
    keys[df.d.values] = "emb:device:" + df.device_id.values.astype(str)
    return keys


def load_model():
    ck = torch.load(f"{path('out', 'models')}/graphsage.pt", weights_only=False)
    model = GraphSAGEClassifier()
    model.load_state_dict(ck["state"])
    return model.eval()


@torch.no_grad()
def embed(model, x, ei):
    """The two SAGEConv layers of the trained model (eval mode: no dropout)."""
    return F.relu(model.c2(F.relu(model.c1(x, ei)), ei))


def refresh(db, df, n_nodes, sizes, model, keys, as_of=None):
    t0 = time.perf_counter()
    past = df if as_of is None else df[df.timestamp < as_of]
    past = past.assign(day=0)                                        # every past edge is visible
    x, ei = snapshot(past, n_nodes, sizes, 1)
    t1 = time.perf_counter()
    h = embed(model, x, ei).numpy().astype("<f4")
    t2 = time.perf_counter()
    seen = np.zeros(n_nodes, dtype=bool)                             # only nodes that exist so far
    for col in ("u", "d"):
        seen[past[col].values] = True
    seen[past.v.values[past.v.values >= 0]] = True
    if "user_vpa" in past:
        seen[past.own.values] = True
    pipe = db.pipeline(transaction=False)
    idx = np.flatnonzero(seen)
    for start in range(0, len(idx), 5000):
        chunk = idx[start:start + 5000]
        pipe.mset({keys[i]: h[i].tobytes() for i in chunk})
    stamp = past.timestamp.max() if len(past) else pd.NaT
    pipe.set("emb:dim", str(DIM))
    pipe.execute()
    db.set("emb:version", f"{datetime.now(timezone.utc).isoformat(timespec='seconds')}|{stamp}")
    t3 = time.perf_counter()
    return dict(nodes=int(seen.sum()), edges=int(ei.shape[1] // 2), graph_s=t1 - t0, gnn_s=t2 - t1,
                write_s=t3 - t2, total_s=t3 - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--every", type=int, default=300, help="seconds between refreshes")
    ap.add_argument("--as-of", default=None, help="only edges before this time, e.g. 2026-08-29")
    ap.add_argument("--store", choices=["redis", "memory"], default="redis")
    ap.add_argument("--redis-url", default=None)
    a = ap.parse_args()

    db = connect(a.store, a.redis_url)
    df, n_nodes, sizes = load()
    model, keys = load_model(), node_keys(df, n_nodes, sizes)
    as_of = pd.Timestamp(a.as_of) if a.as_of else None
    while True:
        s = refresh(db, df, n_nodes, sizes, model, keys, as_of)
        print(f"[{datetime.now():%H:%M:%S}] refreshed {s['nodes']} node embeddings ({s['edges']} edges) in "
              f"{s['total_s']:.2f}s  (graph {s['graph_s']:.2f}s, GNN {s['gnn_s']:.2f}s, write {s['write_s']:.2f}s)")
        if a.once:
            break
        time.sleep(a.every)


if __name__ == "__main__":
    main()
