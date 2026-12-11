"""
edge_importance.py - which graph edges drove GraphSAGE's score for one transaction? (guide 8.6)

Method: gradient saliency on edge masks. Every edge of the transaction's 2-hop computation graph
gets a mask weight 1.0 inside every SAGEConv layer; importance = |d logit / d mask|, the two
directions of an undirected edge are summed, and scores are scaled so the top edge is 1.0.
Same snapshot protocol as training: a transaction on day d sees only edges from days < d.

Used by backend/services/graph_service.py:
    edge_importance(txn_id, top=40) -> {"graphsage_prob": float,
                                        "top_edges": [{"source", "target", "importance"}, ...]}
CLI:  python ml/graph/edge_importance.py [txn_id]
"""
import json
import os
import sys
from functools import lru_cache

import numpy as np
import torch
from torch_geometric.explain.algorithm.utils import clear_masks, set_masks
from torch_geometric.utils import k_hop_subgraph

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_graphsage import load, load_checkpoint, snapshot  # noqa: E402
from config import path  # noqa: E402  (train_graphsage put ml/ on sys.path)


@lru_cache(maxsize=1)
def context():
    """Transactions, node names and the trained model (loaded once)."""
    df, n_nodes, sizes = load()
    model, ck = load_checkpoint()
    U, V, _ = sizes
    names = np.empty(n_nodes, dtype=object)
    names[df.u.values] = df.user_id.values
    vp = df[df.v >= 0]
    names[vp.v.values] = vp.receiver_vpa.values
    if "user_vpa" in df:
        names[df.own.values] = df.user_vpa.values
    names[df.d.values] = df.device_id.values
    kinds = np.array(["user"] * U + ["vpa"] * V + ["device"] * (n_nodes - U - V), dtype=object)
    row_of = {t: i for i, t in enumerate(df.txn_id.values)}
    return df, n_nodes, sizes, model, names, kinds, row_of, ck["threshold"], ck["params"]["max_nb"]


@lru_cache(maxsize=32)
def day_graph(d):
    df, n_nodes, sizes, *_, max_nb = context()
    return snapshot(df, n_nodes, sizes, d, max_nb)


def explain(txn_id, model=None):
    """Full result for one transaction: probability, its centre nodes and every edge of the
    2-hop computation graph as (global_a, global_b, importance), sorted by importance.
    model: another trained GraphSAGEClassifier with the same settings (default: the deployed graphsage.pt)."""
    df, n_nodes, _, deployed, names, kinds, row_of, thr, _ = context()
    model = deployed if model is None else model
    r = df.iloc[row_of[txn_id]]
    x, ei = day_graph(int(r.day))
    centres = [int(r.u), int(r.d)] + ([int(r.v)] if r.v >= 0 else [])
    subset, sub_ei, mapping, _ = k_hop_subgraph(torch.tensor(centres), model.layers, ei, relabel_nodes=True,
                                                num_nodes=n_nodes)
    u, dv = mapping[0:1], mapping[1:2]
    v = mapping[2:3] if r.v >= 0 else torch.tensor([-1])
    e = torch.tensor([[r.log_amt / 12, r.night, float(r.v < 0)]], dtype=torch.float32)

    mask = torch.ones(sub_ei.shape[1], requires_grad=True)
    set_masks(model, mask, sub_ei, apply_sigmoid=False)
    try:
        logit = model(x[subset], sub_ei, u, v, dv, e)
        logit.sum().backward()
    finally:
        clear_masks(model)
    grad = mask.grad.abs().numpy() if mask.grad is not None else np.zeros(sub_ei.shape[1])

    a, b = subset[sub_ei[0]].numpy(), subset[sub_ei[1]].numpy()
    lo, hi = np.minimum(a, b), np.maximum(a, b)                       # user < vpa < device in index order
    score = {}
    for i, j, g in zip(lo, hi, grad):
        score[(i, j)] = score.get((i, j), 0.0) + float(g)
    top = max(score.values()) if score else 1.0
    edges = sorted(((i, j, s / top if top > 0 else 0.0) for (i, j), s in score.items()),
                   key=lambda t: -t[2])
    prob = float(torch.sigmoid(logit).item())
    return dict(prob=prob, threshold=thr, centres=centres, edges=edges, names=names, kinds=kinds,
                day=int(r.day), inputs=(x[subset], sub_ei, u, v, dv, e), subset=subset.numpy(), model=model)


@torch.no_grad()
def prob_without(ex, drop):
    """GraphSAGE probability with the given undirected edges (global id pairs) removed from the computation graph."""
    model = ex.get("model") or context()[3]
    x, sub_ei, u, v, dv, e = ex["inputs"]
    a, b = ex["subset"][sub_ei[0].numpy()], ex["subset"][sub_ei[1].numpy()]
    key = np.minimum(a, b) * (len(ex["names"]) + 1) + np.maximum(a, b)
    gone = {min(i, j) * (len(ex["names"]) + 1) + max(i, j) for i, j in drop}
    keep = torch.tensor(~np.isin(key, list(gone)))
    return float(torch.sigmoid(model(x, sub_ei[:, keep], u, v, dv, e)).item())


def edge_importance(txn_id, top=40):
    ex = explain(txn_id)
    n = ex["names"]
    return {"graphsage_prob": round(ex["prob"], 4),
            "top_edges": [{"source": n[i], "target": n[j], "importance": round(s, 4)}
                          for i, j, s in ex["edges"][:top]]}


if __name__ == "__main__":
    df = context()[0]
    tid = sys.argv[1] if len(sys.argv) > 1 else df[df.is_fraud == 1].txn_id.iloc[-1]
    print(tid, json.dumps(edge_importance(tid, top=10), indent=2))
