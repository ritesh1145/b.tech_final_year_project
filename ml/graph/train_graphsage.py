"""
train_graphsage.py - GraphSAGE transaction classifier with a strict temporal protocol.

IDEA
  Nodes  : users, payee VPAs, devices.      Edges: user-VPA payments, user-device usage.
  For a transaction on day d, the GNN sees ONLY the graph snapshot of edges from days < d
  (no same-day edges, no labels anywhere in the graph). It embeds the user, payee and
  device nodes, joins them with 3 transaction attributes, and predicts fraud.
  Fine-grained recency (minutes/hours) is left to Ritesh's tabular g_* features; the GNN
  contributes learned multi-hop structure.

SPLIT (identical to Ritesh's baselines) from config.yaml, e.g. 90 days: 0-59 train | 60-74 validation | 75-89 test.
v3 data also has user_vpa: an account's own VPA node is linked to its user node, so money a payee
forwards on (mule rings) is visible as a multi-hop path.
Run:  python ml/graph/train_graphsage.py          (about 5-10 min on CPU)
Out:  <out.docs>/results_gnn.md, <data.gnn_preds>, <out.models>/graphsage.pt
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from torch_geometric.nn import SAGEConv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import load_config, path, split_days  # noqa: E402

RAW = path("data", "raw")
SEEDS = load_config()["seeds"]


# ----------------------------------------------------------------------------- data
def load(raw=RAW):
    df = pd.read_csv(raw, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["day"] = (df.timestamp - df.timestamp.min()).dt.days
    users = {u: i for i, u in enumerate(sorted(df.user_id.unique()))}
    vpa_names = set(df.receiver_vpa.dropna())
    if "user_vpa" in df:                                             # v3: senders' own VPAs are nodes too
        vpa_names |= set(df.user_vpa.dropna())
    vpas = {v: i for i, v in enumerate(sorted(vpa_names))}
    devs = {d: i for i, d in enumerate(sorted(df.device_id.unique()))}
    U, V, D = len(users), len(vpas), len(devs)
    df["u"] = df.user_id.map(users)
    df["v"] = df.receiver_vpa.map(vpas).fillna(-1).astype(int)
    df["v"] = np.where(df.v >= 0, df.v + U, -1)
    df["d"] = df.device_id.map(devs) + U + V
    df["own"] = (df.user_vpa.map(vpas) + U).astype(int) if "user_vpa" in df else -1   # account's own VPA
    df["log_amt"] = np.log1p(df.amount)
    df["night"] = (df.timestamp.dt.hour < 6).astype(float)
    return df, U + V + D, (U, V, D)


def cap_neighbours(ei, k, seed=0):
    """GraphSAGE-style neighbour sampling, fixed per snapshot: every node keeps at most k incoming edges
    (a seeded random choice), so the same day always gives the same graph (training, offline and live)."""
    if k is None or ei.shape[1] == 0:
        return ei
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ei.shape[1])
    e = ei[:, perm]
    order = np.argsort(e[1], kind="stable")
    e = e[:, order]
    first = np.r_[0, np.flatnonzero(np.diff(e[1])) + 1]
    rank = np.arange(e.shape[1]) - np.repeat(first, np.diff(np.r_[first, e.shape[1]]))
    return e[:, rank < k]


def snapshot(df, n_nodes, sizes, d, max_nb=None):
    """Graph built ONLY from transactions on days < d. Returns (x, edge_index).
    max_nb: keep at most max_nb neighbours per node (None = all, the default model)."""
    past = df[df.day < d]
    U, V, D = sizes
    x = np.zeros((n_nodes, 7), dtype=np.float32)
    x[:U, 0], x[U:U + V, 1], x[U + V:, 2] = 1, 1, 1                  # node type one-hot
    src, dst, amt, night = [], [], [], []
    pv = past[past.v >= 0]
    for a, b, p in ((past.u.values, past.d.values, past), (pv.u.values, pv.v.values, pv)):
        src.append(a); dst.append(b); amt.append(p.log_amt.values); night.append(p.night.values)
    po = past[past.own >= 0]
    if len(po):                                                      # user <-> own VPA ("owns" edge)
        src.append(po.u.values); dst.append(po.own.values)
        amt.append(np.zeros(len(po))); night.append(np.zeros(len(po)))
    s, t = np.concatenate(src), np.concatenate(dst)
    am, ni = np.concatenate(amt), np.concatenate(night)
    if len(s):
        for node_ids, other in ((s, t), (t, s)):                     # both endpoints
            cnt = np.bincount(node_ids, minlength=n_nodes).astype(np.float32)
            safe = np.maximum(cnt, 1)
            pairs = np.unique(np.stack([node_ids, other], 1), axis=0)
            nn_cnt = np.bincount(pairs[:, 0], minlength=n_nodes).astype(np.float32)
            x[:, 3] += np.log1p(cnt)
            x[:, 4] += np.log1p(nn_cnt)
            x[:, 5] += np.bincount(node_ids, weights=am, minlength=n_nodes) / safe
            x[:, 6] += np.bincount(node_ids, weights=ni, minlength=n_nodes) / safe
        pairs = np.unique(np.stack([s, t], 1), axis=0)
        ei = cap_neighbours(np.concatenate([pairs.T, pairs.T[::-1]], axis=1), max_nb, seed=d)   # undirected
    else:
        ei = np.zeros((2, 0), dtype=np.int64)
    return torch.tensor(x), torch.tensor(ei, dtype=torch.long)


# ----------------------------------------------------------------------------- model
class GraphSAGEClassifier(nn.Module):
    """layers SAGEConv layers of size hid (c1, c2, then extra ones), then a small head on [user, payee, device, e]."""

    def __init__(self, in_dim=7, hid=64, edge_dim=3, use_edge_feats=True, layers=2):
        super().__init__()
        self.c1 = SAGEConv(in_dim, hid)
        if layers >= 2:
            self.c2 = SAGEConv(hid, hid)
        self.extra = nn.ModuleList([SAGEConv(hid, hid) for _ in range(layers - 2)])
        self.layers = layers
        self.use_edge_feats = use_edge_feats
        self.head = nn.Sequential(nn.Linear(3 * hid + (edge_dim if use_edge_feats else 0), hid),
                                  nn.ReLU(), nn.Dropout(0.2), nn.Linear(hid, 1))

    def convs(self):
        return [self.c1] + ([self.c2] if self.layers >= 2 else []) + list(self.extra)

    def forward(self, x, ei, u, v, d, e):
        cs = self.convs()
        h = F.relu(cs[0](x, ei))
        for c in cs[1:]:
            h = F.dropout(h, 0.2, self.training)
            h = F.relu(c(h, ei))
        hv = h[v.clamp(min=0)] * (v >= 0).float().unsqueeze(1)       # zero vector if no payee
        parts = [h[u], hv, h[d]] + ([e] if self.use_edge_feats else [])
        return self.head(torch.cat(parts, 1)).squeeze(1)


def day_tensors(df, d):
    r = df[df.day == d]
    e = np.stack([r.log_amt.values / 12, r.night.values, (r.v < 0).astype(float).values], 1)
    return (torch.tensor(r.u.values), torch.tensor(r.v.values), torch.tensor(r.d.values),
            torch.tensor(e, dtype=torch.float32), torch.tensor(r.is_fraud.values, dtype=torch.float32), r.index.values)


# ----------------------------------------------------------------------------- train / eval
def predict(model, snaps, tens, days):
    model.eval()
    idx, probs = [], []
    with torch.no_grad():
        for d in days:
            u, v, dv, e, y, ix = tens[d]
            if len(ix) == 0:
                continue
            x, ei = snaps[d]
            probs.append(torch.sigmoid(model(x, ei, u, v, dv, e)).numpy()); idx.append(ix)
    return np.concatenate(idx), np.concatenate(probs)


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    return float(th[int(np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)))])


def gnn_params():
    """Model settings from the config's gnn: section (defaults = the original model)."""
    p = {"hid": 64, "layers": 2, "max_nb": None, "lr": 0.005}
    p.update(load_config().get("gnn") or {})
    return p


def model_kwargs(p):
    return {"hid": p["hid"], "layers": p["layers"]}


def load_checkpoint(file=None):
    """(model in eval mode, checkpoint). Checkpoints saved before the gnn: settings existed use the defaults."""
    ck = torch.load(file or f"{path('out', 'models')}/graphsage.pt", weights_only=False)
    ck.setdefault("params", {"hid": 64, "layers": 2, "max_nb": None, "lr": 0.005})
    model = GraphSAGEClassifier(**model_kwargs(ck["params"]))
    model.load_state_dict(ck["state"])
    return model.eval(), ck


def run(df, snaps, tens, seed, epochs, use_edge_feats=True, verbose=False, params=None):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    tr_end, va_end, n_days = split_days(df.timestamp)
    tr_days, va_days, te_days = list(range(0, tr_end)), list(range(tr_end, va_end)), list(range(va_end, n_days))
    pos = df[df.day < tr_end].is_fraud.mean()
    pw = torch.tensor((1 - pos) / pos)
    p = params or gnn_params()
    model = GraphSAGEClassifier(use_edge_feats=use_edge_feats, **model_kwargs(p))
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"], weight_decay=1e-5)
    best, best_state, wait = -1, None, 0
    for ep in range(epochs):
        model.train()
        for d in random.sample(tr_days, len(tr_days)):
            u, v, dv, e, y, ix = tens[d]
            if len(ix) == 0:
                continue
            x, ei = snaps[d]
            loss = F.binary_cross_entropy_with_logits(model(x, ei, u, v, dv, e), y, pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
        ix, p = predict(model, snaps, tens, va_days)
        score = average_precision_score(df.is_fraud.values[ix], p)
        if verbose:
            print(f"  epoch {ep + 1:2d} val PR-AUC {score:.4f}")
        if score > best:
            best, wait = score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 6:
                break
    model.load_state_dict(best_state)
    iv, pv = predict(model, snaps, tens, va_days)
    it, pt = predict(model, snaps, tens, te_days)
    thr = best_threshold(df.is_fraud.values[iv], pv)
    yt, yh = df.is_fraud.values[it], (pt >= thr).astype(int)
    m = dict(PR_AUC=average_precision_score(yt, pt), ROC_AUC=roc_auc_score(yt, pt),
             Precision=precision_score(yt, yh), Recall=recall_score(yt, yh), F1=f1_score(yt, yh))
    return model, thr, m, (iv, pv, it, pt)


def md(rows):
    cols = list(rows[0].keys())
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    return "\n".join(out + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--quick", action="store_true", help="1 seed, 8 epochs (smoke test)")
    a = ap.parse_args()
    seeds, epochs = ([42], 8) if a.quick else (SEEDS, a.epochs)

    t0 = time.time()
    df, n_nodes, sizes = load()
    print(f"nodes {n_nodes} (users {sizes[0]}, VPAs {sizes[1]}, devices {sizes[2]}) | txns {len(df)}")
    n_days = split_days(df.timestamp)[2]
    params = gnn_params()
    print("model settings:", params)
    snaps = {d: snapshot(df, n_nodes, sizes, d, params["max_nb"]) for d in range(n_days)}
    tens = {d: day_tensors(df, d) for d in range(n_days)}
    print(f"built {n_days} daily snapshots in {time.time() - t0:.0f}s "
          f"(day {n_days - 1} graph: {snaps[n_days - 1][1].shape[1] // 2} edges)")

    preds = pd.DataFrame({"txn_id": df.txn_id})
    table, variants = [], [("GraphSAGE (graph + amount/time)", True), ("GraphSAGE (graph structure only)", False)]
    final = None
    for name, ef in variants:
        ms = []
        for s in seeds:
            model, thr, m, (iv, pv, it, pt) = run(df, snaps, tens, s, epochs, ef, verbose=(s == seeds[0] and ef))
            ms.append(m)
            if ef:
                col = np.full(len(df), np.nan); col[iv] = pv; col[it] = pt
                preds[f"gnn_prob_s{s}"] = col
                if s == seeds[0]:
                    final = (model, thr, it, pt)
            print(f"{name} seed {s}: test PR-AUC {m['PR_AUC']:.3f} F1 {m['F1']:.3f}")
        row = {"Model": name}
        for k in ms[0]:
            v = np.array([m[k] for m in ms]); row[k] = f"{v.mean():.3f} ± {v.std():.3f}"
        table.append(row)

    model, thr, it, pt = final
    tt = df.loc[it].assign(pred=(pt >= thr).astype(int))
    scen = (tt[tt.is_fraud == 1].groupby("fraud_scenario").pred.agg(["count", "mean"]).round(3)
            .rename(columns={"count": "n_test_frauds", "mean": "recall"}).reset_index())
    preds.to_csv(path("data", "gnn_preds"), index=False)
    torch.save({"state": model.state_dict(), "threshold": thr, "params": params},
               f"{path('out', 'models')}/graphsage.pt")
    rep = f"""# GraphSAGE results (time-based split, same as the XGBoost baselines)

Snapshot protocol: a transaction on day d sees only edges from days < d. No labels in the graph.
Mean ± std over {len(seeds)} seeds. Threshold from validation. Primary metric: PR-AUC.
Model settings (config `gnn:` section, chosen by `ml/graph/tune_graphsage.py` on validation PR-AUC): hidden {params["hid"]},
layers {params["layers"]}, neighbours per node {params["max_nb"] or "all"}, learning rate {params["lr"]}.

## Standalone GraphSAGE
{md(table)}

## Recall by fraud scenario (GraphSAGE with edge attributes, seed {seeds[0]}, test set)
{md(scen.to_dict('records'))}

"Legit ..." rows are payments that look like a normal scenario but carry a fraud label: flipped labels from the
generator's label noise (the noise ids file next to the raw data); the graph has no fraud structure to find for them.

## Related results
- Tuning (hidden size, layers, neighbours, learning rate; chosen on validation PR-AUC): `results_gnn_tuning.md`
- Quality of the edge explanations per fraud scenario (hit@5, fidelity): `results_explanation_quality.md`
- GraphSAGE fused with XGBoost, offline and live in the API: `results_fusion.md`, `results_live_graph.md`
- Ranking quality for a review list: `results_precision_at_k.md`
- Example fraud subgraphs from the data: `images/example_graph.png` (one file per panel: `images/example_graph_*.png`,
  drawn by `ml/graph/draw_example_graph.py`)
"""
    open(f"{path('out', 'docs')}/results_gnn.md", "w", encoding="utf-8").write(rep)
    print(rep)
    print(f"total time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
