"""
evidence.py - graph evidence for ONE transaction (feeds Aditi's graph_evidence field and /api/graph).

Uses only transactions strictly BEFORE the one being explained, and never any label.
Returns a small subgraph (nodes + edges) and a plain-language summary.

Two ways to compute the same thing:
  EventIndex(df).build(txn_id)   - used by the API: per-payee/device/user row lists built once, ~1 ms per call
  build_evidence(df, txn_id)     - reference: scans the whole table with pandas (~25-45 ms per call)
ml/evaluation/evidence_parity.py checks that both give identical output on every test-period transaction.

Python use:   from evidence import EventIndex, load_events;  EventIndex(load_events()).build(txn_id)
CLI:          python ml/graph/evidence.py [txn_id]       (default: a fraud txn from the test period)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import path as cfg_path, split_masks  # noqa: E402

DAY, TEN_MIN = 24 * 3600 * 10**9, 10 * 60 * 10**9         # in ns, EventIndex keeps times as int64 ns


def load_events(path=None):
    return pd.read_csv(path or cfg_path("data", "raw"), parse_dates=["timestamp"]).sort_values("timestamp").set_index("txn_id")


def _ts(x):
    return str(x)[:16]


def _latest_first(last_ts):
    """{key: (ts, ts_text)} -> [(key, ts_text)], newest first; equal times keep key order, as pandas does here."""
    return [(k, v[1]) for k, v in sorted(sorted(last_ts.items()), key=lambda kv: kv[1][0], reverse=True)]


class EventIndex:
    """Row positions of every payee, device and user, in time order, built once (~0.3 s for 30k rows).
    Rows of a group strictly before t are a prefix of that group (df is sorted by time), found by binary search."""

    def __init__(self, df):
        self.df = df
        self.pos = {t: i for i, t in enumerate(df.index)}
        # plain numpy arrays: pandas extension arrays are ~10x slower to index element by element
        self.ts = df.timestamp.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        self.ts_text = np.array([_ts(x) for x in df.timestamp], dtype=object)
        self.user, self.vpa, self.dev = (df[c].to_numpy(dtype=object) for c in ("user_id", "receiver_vpa", "device_id"))
        self.amount = df.amount.to_numpy(dtype=float)
        self.groups = {col: {k: (p, self.ts[p]) for k, p in df.groupby(col, sort=False).indices.items()}
                       for col in ("receiver_vpa", "device_id", "user_id")}

    def before(self, col, key, t):
        """Positions of rows with df[col] == key and timestamp < t, oldest first."""
        g = self.groups[col].get(key)
        if g is None:
            return np.empty(0, dtype=np.int64)
        p, ts = g
        return p[:np.searchsorted(ts, t, side="left")]

    def _last(self, rows, keys):
        """{key: (ts, ts_text)} of the newest row per key (rows are oldest first, so the last one wins)."""
        return {k: (self.ts[i], self.ts_text[i]) for k, i in zip(keys[rows], rows)}

    def build(self, txn_id, **kw):
        i = self.pos[txn_id]
        t, user, vpa, dev = self.ts[i], self.user[i], self.vpa[i], self.dev[i]
        agg = {}
        if isinstance(vpa, str):
            rows = self.before("receiver_vpa", vpa, t)
            r_ts = self.ts[rows]
            agg.update(payers=_latest_first(self._last(rows, self.user)),
                       recent24=len(set(self.user[rows[r_ts >= t - DAY]])),
                       prior_by_user=int((self.user[rows] == user).sum()),
                       first_seen=self.ts_text[rows[0]] if len(rows) else None)
        rows = self.before("device_id", dev, t)
        rows = rows[self.user[rows] != user]
        agg["same_dev"] = _latest_first(self._last(rows, self.user))
        rows = self.before("user_id", user, t)
        agg["recent10"] = int((self.ts[rows] >= t - TEN_MIN).sum())
        rows = rows[pd.notna(self.vpa[rows])]
        agg["own"] = _latest_first(self._last(rows, self.vpa))
        return _evidence(txn_id, user, vpa, dev, float(self.amount[i]), self.ts_text[i], agg, **kw)


def build_evidence(df, txn_id, **kw):
    """Reference version: scans the whole table with pandas."""
    r = df.loc[txn_id]
    t, user, vpa, dev = r.timestamp, r.user_id, r.receiver_vpa, r.device_id
    past = df[df.timestamp < t]
    agg = {}
    if isinstance(vpa, str):
        to_payee = past[past.receiver_vpa == vpa]
        payers = to_payee.groupby("user_id").timestamp.max().sort_values(ascending=False, kind="stable")
        agg.update(payers=[(u, _ts(x)) for u, x in payers.items()],
                   recent24=to_payee[to_payee.timestamp >= t - pd.Timedelta(hours=24)].user_id.nunique(),
                   prior_by_user=int((to_payee.user_id == user).sum()),
                   first_seen=_ts(to_payee.timestamp.min()) if len(to_payee) else None)
    same_dev = past[(past.device_id == dev) & (past.user_id != user)].groupby("user_id").timestamp.max()
    agg["same_dev"] = [(u, _ts(x)) for u, x in same_dev.sort_values(ascending=False, kind="stable").items()]
    own = past[(past.user_id == user) & past.receiver_vpa.notna()].groupby("receiver_vpa").timestamp.max()
    agg["own"] = [(v, _ts(x)) for v, x in own.sort_values(ascending=False, kind="stable").items()]
    agg["recent10"] = int(((past.user_id == user) & (past.timestamp >= t - pd.Timedelta(minutes=10))).sum())
    return _evidence(txn_id, user, vpa, dev, float(r.amount), _ts(t), agg, **kw)


def _evidence(txn_id, user, vpa, dev, amount, t_text, agg, max_payers=8, max_devices=5, max_payees=5):
    """Subgraph + notes from the aggregates of earlier events (lists of (key, time text), newest first)."""
    has_vpa = isinstance(vpa, str)
    nodes = {user: "user", dev: "device"}
    edges, notes = [], []
    if has_vpa:
        nodes[vpa] = "vpa"
        edges.append({"source": user, "target": vpa, "label": "this payment", "amount": amount,
                      "timestamp": t_text, "current": True})
    edges.append({"source": user, "target": dev, "label": "used device", "timestamp": t_text, "current": True})

    summary = {"payee": vpa if has_vpa else None}
    if has_vpa:
        payers, recent24, prior_by_user = agg["payers"], int(agg["recent24"]), agg["prior_by_user"]
        summary.update(payee_distinct_payers_total=len(payers), payee_distinct_payers_24h=recent24,
                       payee_first_seen=agg["first_seen"], user_prior_payments_to_payee=prior_by_user)
        for u, ts in payers[:max_payers]:
            nodes.setdefault(u, "user")
            edges.append({"source": u, "target": vpa, "label": "earlier payment", "timestamp": ts})
        if not payers:
            notes.append("This payee has never been paid before in the system.")
        elif recent24 >= 3:
            notes.append(f"{recent24} different people paid this payee in the last 24 hours.")
        if prior_by_user == 0:
            notes.append("This user has never paid this payee before.")

    same_dev = agg["same_dev"]
    summary["device_other_users"] = len(same_dev)
    for u, ts in same_dev[:max_devices]:
        nodes.setdefault(u, "user")
        edges.append({"source": u, "target": dev, "label": "also used device", "timestamp": ts})
    if len(same_dev) >= 2:
        notes.append(f"This device was also used by {len(same_dev)} other accounts.")

    for v, ts in agg["own"][:max_payees]:
        if v != vpa:
            nodes.setdefault(v, "vpa")
            edges.append({"source": user, "target": v, "label": "usual payee", "timestamp": ts})
    recent10 = agg["recent10"]
    summary["user_txns_last_10min"] = recent10
    if recent10 >= 2:
        notes.append(f"This user made {recent10} other transactions in the last 10 minutes.")
    if not notes:
        notes.append("No unusual graph pattern found around this transaction.")

    return {"txn_id": txn_id, "vpa": summary["payee"], "summary": summary, "explanation": notes,
            "nodes": [{"id": k, "type": v} for k, v in nodes.items()], "edges": edges}


if __name__ == "__main__":
    events = load_events()
    test = split_masks(events.timestamp)[2]
    tid = sys.argv[1] if len(sys.argv) > 1 else events[(events.fraud_scenario == "Mule Fan-In") & test].index[5]
    print(json.dumps(EventIndex(events).build(tid), indent=2)[:2500])
