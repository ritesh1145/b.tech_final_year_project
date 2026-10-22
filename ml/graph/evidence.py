"""
evidence.py - graph evidence for ONE transaction (feeds Aditi's graph_evidence field and /api/graph).

Uses only transactions strictly BEFORE the one being explained, and never any label.
Returns a small subgraph (nodes + edges) and a plain-language summary.

Python use:   from evidence import build_evidence, load_events
CLI:          python ml/graph/evidence.py [txn_id]       (default: a fraud txn from the test period)
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import path as cfg_path, split_masks  # noqa: E402


def load_events(path=None):
    return pd.read_csv(path or cfg_path("data", "raw"), parse_dates=["timestamp"]).sort_values("timestamp").set_index("txn_id")


def _ts(x):
    return str(x)[:16]


def build_evidence(df, txn_id, max_payers=8, max_devices=5, max_payees=5):
    r = df.loc[txn_id]
    t, user, vpa, dev = r.timestamp, r.user_id, r.receiver_vpa, r.device_id
    has_vpa = isinstance(vpa, str)
    past = df[df.timestamp < t]

    nodes = {user: "user", dev: "device"}
    edges, notes = [], []
    if has_vpa:
        nodes[vpa] = "vpa"
        edges.append({"source": user, "target": vpa, "label": "this payment", "amount": float(r.amount),
                      "timestamp": _ts(t), "current": True})
    edges.append({"source": user, "target": dev, "label": "used device", "timestamp": _ts(t), "current": True})

    summary = {"payee": vpa if has_vpa else None}
    if has_vpa:
        to_payee = past[past.receiver_vpa == vpa]
        payers = to_payee.groupby("user_id").timestamp.max().sort_values(ascending=False)
        recent24 = to_payee[to_payee.timestamp >= t - pd.Timedelta(hours=24)].user_id.nunique()
        prior_by_user = int((to_payee.user_id == user).sum())
        summary.update(payee_distinct_payers_total=int(payers.size), payee_distinct_payers_24h=int(recent24),
                       payee_first_seen=_ts(to_payee.timestamp.min()) if len(to_payee) else None,
                       user_prior_payments_to_payee=prior_by_user)
        for u, ts in payers.head(max_payers).items():
            nodes.setdefault(u, "user")
            edges.append({"source": u, "target": vpa, "label": "earlier payment", "timestamp": _ts(ts)})
        if payers.size == 0:
            notes.append("This payee has never been paid before in the system.")
        elif recent24 >= 3:
            notes.append(f"{recent24} different people paid this payee in the last 24 hours.")
        if prior_by_user == 0:
            notes.append("This user has never paid this payee before.")

    same_dev = past[(past.device_id == dev) & (past.user_id != user)].groupby("user_id").timestamp.max()
    same_dev = same_dev.sort_values(ascending=False)
    summary["device_other_users"] = int(same_dev.size)
    for u, ts in same_dev.head(max_devices).items():
        nodes.setdefault(u, "user")
        edges.append({"source": u, "target": dev, "label": "also used device", "timestamp": _ts(ts)})
    if same_dev.size >= 2:
        notes.append(f"This device was also used by {same_dev.size} other accounts.")

    own = past[(past.user_id == user) & past.receiver_vpa.notna()].groupby("receiver_vpa").timestamp.max()
    for v, ts in own.sort_values(ascending=False).head(max_payees).items():
        if v != vpa:
            nodes.setdefault(v, "vpa")
            edges.append({"source": user, "target": v, "label": "usual payee", "timestamp": _ts(ts)})
    recent10 = int(((past.user_id == user) & (past.timestamp >= t - pd.Timedelta(minutes=10))).sum())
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
    print(json.dumps(build_evidence(events, tid), indent=2)[:2500])
