"""
live_features.py - the history (B) and graph (C) features, computed live from Redis (guide, Phase 3).

Training builds these features offline from the whole history (build_features.group_b and
graph/graph_features.py). The live app cannot replay the history for every check, so it keeps running
state in Redis instead:

    feats = store.get_features(txn)     # BEFORE the payment is recorded (what the model sees)
    store.update_features(txn)          # AFTER the check, so the next one sees this payment

Read-before-update is the same rule the offline scripts follow, so the values must match the offline
features.csv exactly - ml/evaluation/feature_parity.py checks this by replaying the dataset.

Redis keys (prefix "feat:", so they never clash with Pareekshit's "emb:" embedding keys):
  feat:user:<u>            hash  n, sum_amt, max_amt, sum_hour, last_ts    -> b_* features, g_user_history_len
  feat:user:<u>:ts         zset  member txn id, score epoch seconds (last 24 h)
                                                   -> b_txn_count_24h, g_user_txn_count_10min
  feat:user:<u>:payees     set   payees this user paid before   -> b_user_unique_vpas, g_user_is_new_vpa
  feat:vpa:<v>:payers      set   users who ever paid this payee -> g_vpa_distinct_payers_total, never_seen
  feat:vpa:<v>:recent      zset  member "<txn id>|<user>", score epoch seconds (last 24 h)
                                                   -> g_vpa_distinct_payers_24h, g_vpa_txn_count_1h
  feat:dev:<d>:users       set   users seen on this device       -> g_device_distinct_users
  feat:acct:<v>:out        zset  debits sent BY the account that owns VPA v (last 24 h; v3 data only)
                                                   -> g_vpa_out_txn_24h
Ids can be hashed before they become keys (pass key_fn, e.g. the backend's salted hash_id), so Redis
never holds raw user ids or VPAs. Windows keep entries exactly 24 h / 1 h / 10 min old, like the offline
code (it drops only entries OLDER than the window).

A transaction is a dict with: txn_id, timestamp (datetime), user_id, receiver_vpa (or None),
device_id, amount, and for v3 data txn_type and user_vpa (the sender's own VPA).
"""
import math
from typing import Callable, Optional

DAY, HOUR, TEN_MIN = 86400, 3600, 600
B_FEATURES = ["b_amount_vs_user_mean", "b_amount_vs_user_max", "b_hours_since_last",
              "b_txn_count_24h", "b_user_unique_vpas", "b_hour_deviation"]
C_FEATURES = ["g_vpa_distinct_payers_total", "g_vpa_distinct_payers_24h", "g_vpa_txn_count_1h",
              "g_vpa_never_seen_before", "g_device_distinct_users", "g_user_is_new_vpa",
              "g_user_txn_count_10min", "g_user_history_len"]
OUT_FEATURE = "g_vpa_out_txn_24h"          # only when the data has user_vpa (v3)


def connect(url: Optional[str] = None):
    """Real Redis at url (or REDIS_URL); falls back to an in-memory fakeredis server.
    Returns (client, backend_name)."""
    import os
    url = url or os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    try:
        import redis
        r = redis.Redis.from_url(url, socket_connect_timeout=1.5, decode_responses=True)
        r.ping()
        return r, f"redis ({url})"
    except Exception:                                    # noqa: BLE001
        import fakeredis
        return fakeredis.FakeRedis(decode_responses=True), "fakeredis (in-memory, lost on restart)"


def _ok(v) -> bool:
    return isinstance(v, str) and v != ""


class LiveFeatureStore:
    def __init__(self, client, key_fn: Callable[[str], str] = str, track_out: bool = False):
        self.r = client
        self.k = key_fn
        self.track_out = track_out                       # True for v3 data (g_vpa_out_txn_24h)

    # ---------------- keys ----------------
    def _user(self, u): return f"feat:user:{self.k(u)}"
    def _vpa(self, v): return f"feat:vpa:{self.k(v)}"
    def _dev(self, d): return f"feat:dev:{self.k(d)}"
    def _acct(self, v): return f"feat:acct:{self.k(v)}:out"

    # ---------------- read (before the payment) ----------------
    def get_features(self, txn: dict) -> dict:
        return self._read(txn)[0]

    def _read(self, txn: dict):
        """(features, the user's max amount so far)."""
        t = txn["timestamp"].timestamp()
        u, v, d = txn["user_id"], txn.get("receiver_vpa"), txn["device_id"]
        has_vpa = _ok(v)
        uk = self._user(u)
        p = self.r.pipeline(transaction=False)
        p.hmget(uk, "n", "sum_amt", "max_amt", "sum_hour", "last_ts")
        p.zcount(f"{uk}:ts", t - DAY, "+inf")
        p.zcount(f"{uk}:ts", t - TEN_MIN, "+inf")
        p.scard(f"{uk}:payees")
        p.sismember(f"{self._dev(d)}:users", self.k(u))
        p.scard(f"{self._dev(d)}:users")
        if has_vpa:
            vk = self._vpa(v)
            p.sismember(f"{uk}:payees", self.k(v))
            p.scard(f"{vk}:payers")
            p.zrangebyscore(f"{vk}:recent", t - DAY, "+inf", withscores=True)
            if self.track_out:
                p.zcount(self._acct(v), t - DAY, "+inf")
        res = p.execute()

        n_raw, s_amt, mx, s_hour, last_ts = res[0]
        n = int(n_raw or 0)
        s_amt, mx, s_hour = float(s_amt or 0), float(mx or 0), float(s_hour or 0)
        amt, hour = float(txn["amount"]), txn["timestamp"].hour
        mean_amt = s_amt / n if n else math.nan
        f = {
            "b_amount_vs_user_mean": amt / mean_amt if n and mean_amt > 0 else 1.0,
            "b_amount_vs_user_max": amt / mx if n and mx > 0 else 1.0,
            "b_hours_since_last": (t - float(last_ts)) / 3600 if last_ts is not None else 9999.0,
            "b_txn_count_24h": int(res[1]),
            "b_user_unique_vpas": int(res[3]),
            "b_hour_deviation": abs(hour - s_hour / n) if n else 0.0,
            "g_device_distinct_users": int(res[5]) + (0 if res[4] else 1),
            "g_user_txn_count_10min": int(res[2]),
            "g_user_history_len": n,
        }
        if has_vpa:
            known, payers_total, recent = res[6], int(res[7]), res[8]
            f.update({
                "g_vpa_distinct_payers_total": payers_total,
                "g_vpa_distinct_payers_24h": len({m.split("|", 1)[1] for m, _ in recent}),
                "g_vpa_txn_count_1h": sum(1 for _, s in recent if t - s <= HOUR),
                "g_vpa_never_seen_before": int(payers_total == 0),
                "g_user_is_new_vpa": int(not known),
            })
            if self.track_out:
                f[OUT_FEATURE] = int(res[9])
        else:
            f.update({"g_vpa_distinct_payers_total": 0, "g_vpa_distinct_payers_24h": 0, "g_vpa_txn_count_1h": 0,
                      "g_vpa_never_seen_before": 0, "g_user_is_new_vpa": 0})
            if self.track_out:
                f[OUT_FEATURE] = 0
        return f, mx

    # ---------------- write (after the payment) ----------------
    def update_features(self, txn: dict, max_amt: Optional[float] = None):
        """Records the payment. max_amt: the user's max before this payment, if the caller already read it
        (saves one round trip); otherwise it is read here."""
        t = txn["timestamp"].timestamp()
        u, v, d = txn["user_id"], txn.get("receiver_vpa"), txn["device_id"]
        uk, amt = self._user(u), float(txn["amount"])
        if max_amt is None:
            max_amt = float(self.r.hget(uk, "max_amt") or 0)
        tid = str(txn["txn_id"])
        p = self.r.pipeline(transaction=True)
        p.hincrby(uk, "n", 1)
        p.hincrbyfloat(uk, "sum_amt", amt)
        p.hset(uk, mapping={"max_amt": repr(max(max_amt, amt)), "last_ts": repr(t)})
        p.hincrby(uk, "sum_hour", txn["timestamp"].hour)
        p.zadd(f"{uk}:ts", {tid: t})
        p.zremrangebyscore(f"{uk}:ts", "-inf", f"({t - DAY}")          # keep exactly-24h-old entries
        p.sadd(f"{self._dev(d)}:users", self.k(u))
        if _ok(v):
            vk = self._vpa(v)
            p.sadd(f"{vk}:payers", self.k(u))
            p.zadd(f"{vk}:recent", {f"{tid}|{self.k(u)}": t})
            p.zremrangebyscore(f"{vk}:recent", "-inf", f"({t - DAY}")
            p.sadd(f"{uk}:payees", self.k(v))
        if self.track_out and txn.get("txn_type") == "debit" and _ok(txn.get("user_vpa")):
            ak = self._acct(txn["user_vpa"])
            p.zadd(ak, {tid: t})
            p.zremrangebyscore(ak, "-inf", f"({t - DAY}")
        p.execute()

    def check_and_record(self, txn: dict) -> dict:
        """The live flow: features for this payment, then record it."""
        f, mx = self._read(txn)
        self.update_features(txn, max_amt=mx)
        return f

    def forget_user(self, u) -> dict:
        """'Delete my data': removes this user's own history (feat:user:<u>, :ts, :payees) and the user's id from the
        payers / recent-payments of every payee they paid and from every device's user set. The debits counted
        under the user's own VPA (feat:acct:<v>:out) are keyed by that VPA, not by the user, and expire after 24 h."""
        h, uk = self.k(u), self._user(u)
        payees = list(self.r.smembers(f"{uk}:payees"))
        p = self.r.pipeline()
        for vh in payees:
            p.srem(f"feat:vpa:{vh}:payers", h)
        p.execute()
        recent = 0
        for vh in payees:
            rk = f"feat:vpa:{vh}:recent"
            mine = [m for m in self.r.zrange(rk, 0, -1) if m.endswith(f"|{h}")]
            if mine:
                recent += self.r.zrem(rk, *mine)
        devices = sum(self.r.srem(dk, h) for dk in self.r.scan_iter("feat:dev:*:users", count=1000))
        own = self.r.delete(uk, f"{uk}:ts", f"{uk}:payees")
        return {"user_keys": own, "payees": len(payees), "recent_payments": recent, "devices": devices}

    def clear(self):
        """Deletes every feat:* key (not the emb:* embeddings)."""
        keys = list(self.r.scan_iter("feat:*", count=1000))
        for i in range(0, len(keys), 500):
            self.r.delete(*keys[i:i + 500])
        return len(keys)


def rows(df):
    """Dataset rows (sorted by time) as transaction dicts."""
    cols = [c for c in ("txn_id", "timestamp", "user_id", "receiver_vpa", "device_id", "amount", "txn_type",
                        "user_vpa") if c in df.columns]
    for r in df[cols].itertuples(index=False):
        d = r._asdict()
        if not _ok(d.get("receiver_vpa")):
            d["receiver_vpa"] = None
        yield d


if __name__ == "__main__":
    # Load the dataset history into Redis, so live checks start from the same state as the data.
    import argparse
    import os
    import sys
    import time

    import pandas as pd

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import path  # noqa: E402

    ap = argparse.ArgumentParser(description="Load the dataset history into the Redis feature store.")
    ap.add_argument("--redis-url", default=None)
    ap.add_argument("--until", default=None, help="only transactions before this time, e.g. 2026-06-15")
    ap.add_argument("--clear", action="store_true", help="delete existing feat:* keys first")
    a = ap.parse_args()
    client, backend = connect(a.redis_url)
    df = pd.read_csv(path("data", "raw"), parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if a.until:
        df = df[df.timestamp < pd.Timestamp(a.until)]
    store = LiveFeatureStore(client, track_out="user_vpa" in df.columns)
    if a.clear:
        print("cleared", store.clear(), "keys")
    t0 = time.perf_counter()
    for txn in rows(df):
        store.update_features(txn)
    print(f"loaded {len(df):,} transactions into {backend} in {time.perf_counter() - t0:.1f} s")
