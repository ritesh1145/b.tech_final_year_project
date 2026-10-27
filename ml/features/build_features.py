"""
build_features.py - builds the model-ready feature table.

Group A  (a_*)  SMS-observable: known the moment the SMS arrives, no history needed.
Group B  (b_*)  Per-user history: computed ONLY from that user's earlier transactions.
Group C  (g_*)  Graph features from Pareekshit (ml/graph/graph_features.py), merged on txn_id.

Never used as features: fraud_scenario, user_id, device_id, txn_id, receiver_vpa (raw ids).
Run:  python ml/features/build_features.py
"""
import os
import re
import sys
from collections import defaultdict, deque

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import path  # noqa: E402

RAW = path("data", "raw")
GRAPH = path("data", "graph_features")
OUT = path("data", "features")

SCAM_WORDS = ["refund", "winprize", "secure", "kyc", "cashback", "lottery", "verify", "support", "helpdesk", "reward"]
APPS = ["GPay", "PhonePe", "Paytm", "BHIM", "AmazonPay", "Cred"]


def sender_kind(h):
    h = str(h)
    if re.fullmatch(r"[A-Z]{2}-[A-Z]{4,9}", h):
        return "registered"          # looks like a registered bank header, e.g. AD-HDFCBK
    if re.fullmatch(r"\+?\d{8,14}", h):
        return "numeric"             # a plain phone number
    return "other"


def group_a(df):
    t = df["sms_text"].str.lower()
    v = df["receiver_vpa"].fillna("").str.lower()
    a = pd.DataFrame(index=df.index)
    a["a_amount"] = df["amount"]
    a["a_log_amount"] = np.log1p(df["amount"])
    a["a_hour"] = df["timestamp"].dt.hour
    a["a_dow"] = df["timestamp"].dt.dayofweek
    a["a_is_night"] = (a["a_hour"] < 6).astype(int)
    a["a_sms_len"] = df["sms_text"].str.len()
    a["a_contains_url_or_phone"] = df["contains_url_or_phone"]
    a["a_urgency"] = df["urgency_score"]
    a["a_has_pin_word"] = t.str.contains("pin").astype(int)
    a["a_has_request_word"] = t.str.contains("request|approve|collect").astype(int)
    a["a_has_refund_word"] = t.str.contains("refund|cashback|reward|prize").astype(int)
    a["a_vpa_missing"] = df["receiver_vpa"].isna().astype(int)
    a["a_vpa_scam_word"] = v.apply(lambda x: int(any(w in x for w in SCAM_WORDS)))
    kinds = df["sender_header"].apply(sender_kind)
    for k in ["registered", "numeric", "other"]:
        a[f"a_sender_{k}"] = (kinds == k).astype(int)
    for app in APPS:
        a[f"a_app_{app}"] = (df["app"] == app).astype(int)
    return a


def group_b(df):
    """Rows must be sorted by timestamp. State is read BEFORE it is updated (no leakage)."""
    n, s_amt, mx = defaultdict(int), defaultdict(float), defaultdict(float)
    s_hour, last = defaultdict(float), {}
    recent = defaultdict(deque)
    vpas = defaultdict(set)
    rows = []
    for r in df.itertuples():
        u, t, amt = r.user_id, r.timestamp, r.amount
        while recent[u] and (t - recent[u][0]).total_seconds() > 86400:
            recent[u].popleft()
        k = n[u]
        mean_amt = s_amt[u] / k if k else np.nan
        rows.append((
            amt / mean_amt if k and mean_amt > 0 else 1.0,                  # b_amount_vs_user_mean
            amt / mx[u] if k and mx[u] > 0 else 1.0,                        # b_amount_vs_user_max
            (t - last[u]).total_seconds() / 3600 if u in last else 9999.0,  # b_hours_since_last
            len(recent[u]),                                                 # b_txn_count_24h
            len(vpas[u]),                                                   # b_user_unique_vpas
            abs(t.hour - s_hour[u] / k) if k else 0.0,                      # b_hour_deviation
        ))
        n[u] += 1; s_amt[u] += amt; mx[u] = max(mx[u], amt); s_hour[u] += t.hour
        last[u] = t; recent[u].append(t)
        if isinstance(r.receiver_vpa, str):
            vpas[u].add(r.receiver_vpa)
    cols = ["b_amount_vs_user_mean", "b_amount_vs_user_max", "b_hours_since_last",
            "b_txn_count_24h", "b_user_unique_vpas", "b_hour_deviation"]
    return pd.DataFrame(rows, columns=cols, index=df.index)


def main():
    df = pd.read_csv(RAW, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    parts = [df[["txn_id", "timestamp", "is_fraud", "fraud_scenario"]], group_a(df), group_b(df)]
    out = pd.concat(parts, axis=1)
    if os.path.exists(GRAPH):
        out = out.merge(pd.read_csv(GRAPH), on="txn_id", how="left")
    else:
        print("WARNING: graph_features.csv not found - Group C skipped (pull main from Pareekshit).")
    out.to_csv(OUT, index=False)
    ga = [c for c in out if c.startswith("a_")]; gb = [c for c in out if c.startswith("b_")]
    gc = [c for c in out if c.startswith("g_")]
    print(f"Saved {out.shape} -> {OUT} | A={len(ga)} B={len(gb)} C={len(gc)} features | NaNs={int(out.isna().sum().sum())}")


if __name__ == "__main__":
    main()
