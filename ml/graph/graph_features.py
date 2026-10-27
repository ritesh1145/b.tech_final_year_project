"""
graph_features.py - temporal graph features with NO future leakage.

For every transaction at time t, features use ONLY transactions with
timestamp < t (strictly earlier). The row's own edge and label are never used.

Usage:  python ml/graph/graph_features.py
Reads   data.raw  ->  writes data.graph_features   (paths from config.yaml)
"""
import os
import sys
from collections import defaultdict, deque

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import path  # noqa: E402

IN_PATH = path("data", "raw")
OUT_PATH = path("data", "graph_features")


def prune(dq, now, seconds, tuples=False):
    """Drop entries older than `seconds` (deque holds timestamps or (timestamp, user))."""
    while dq and (now - (dq[0][0] if tuples else dq[0])).total_seconds() > seconds:
        dq.popleft()


def build_features(df):
    df = df.sort_values("timestamp").reset_index(drop=True)
    # v3 data knows each sender's own VPA (user_vpa), so money that a payee account sends ON
    # (mule forwarding) is visible. v2 has no such column and gets exactly the old 8 features.
    track_out = "user_vpa" in df.columns
    acct_out = defaultdict(deque)          # account VPA -> timestamps of its debits in last 24h

    vpa_payers = defaultdict(set)          # VPA -> users who paid it before
    vpa_recent = defaultdict(deque)        # VPA -> (timestamp, user) in last 24h
    dev_users = defaultdict(set)           # device -> users seen on it before
    user_vpas = defaultdict(set)           # user -> VPAs paid before
    user_recent = defaultdict(deque)       # user -> timestamps in last 10 min
    user_count = defaultdict(int)

    out = []
    for r in df.itertuples():
        t, u, v, d = r.timestamp, r.user_id, r.receiver_vpa, r.device_id
        has_vpa = isinstance(v, str)

        # ---- read state (strictly before this transaction) ----
        if has_vpa:
            prune(vpa_recent[v], t, 86400, tuples=True)
            recent_users = {x[1] for x in vpa_recent[v]}
            recent_1h = sum(1 for x in vpa_recent[v] if (t - x[0]).total_seconds() <= 3600)
            f_indeg = len(vpa_payers[v])
            f_payers24 = len(recent_users)
            f_cnt1h = recent_1h
            f_new = int(v not in user_vpas[u])
            f_first_time_vpa = int(f_indeg == 0)
        else:
            f_indeg = f_payers24 = f_cnt1h = 0
            f_new = f_first_time_vpa = 0
        prune(user_recent[u], t, 600)

        row = dict(
            txn_id=r.txn_id,
            g_vpa_distinct_payers_total=f_indeg,
            g_vpa_distinct_payers_24h=f_payers24,
            g_vpa_txn_count_1h=f_cnt1h,
            g_vpa_never_seen_before=f_first_time_vpa,
            g_device_distinct_users=len(dev_users[d]) + (0 if u in dev_users[d] else 1),
            g_user_is_new_vpa=f_new,
            g_user_txn_count_10min=len(user_recent[u]),
            g_user_history_len=user_count[u],
        )
        if track_out:
            if has_vpa:
                prune(acct_out[v], t, 86400)
            row["g_vpa_out_txn_24h"] = len(acct_out[v]) if has_vpa else 0
        out.append(row)

        # ---- update state AFTER reading it ----
        if has_vpa:
            vpa_payers[v].add(u)
            vpa_recent[v].append((t, u))
            user_vpas[u].add(v)
        dev_users[d].add(u)
        user_recent[u].append(t)
        user_count[u] += 1
        if track_out and r.txn_type == "debit":
            acct_out[r.user_vpa].append(t)
    return pd.DataFrame(out)


if __name__ == "__main__":
    data = pd.read_csv(IN_PATH, parse_dates=["timestamp"])
    feats = build_features(data)
    feats.to_csv(OUT_PATH, index=False)
    print(f"Saved {feats.shape} -> {OUT_PATH}")