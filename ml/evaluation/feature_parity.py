"""
feature_parity.py - parity test between the offline features and the live Redis feature store (guide, Phase 3).

Replays the dataset in time order through ml/features/live_features.py. For every transaction it reads the
features BEFORE recording the payment (exactly what the live API would do), then compares each value with
the offline table the models were trained on (features.csv). If they differ, the app scores differently
from the experiments.

Run from the repo root:
    python ml/evaluation/feature_parity.py                        (v2, config.yaml)
    UPI_CONFIG=config_v3.yaml python ml/evaluation/feature_parity.py
Options: --redis-url redis://localhost:6379/1 (real Redis; default falls back to in-memory fakeredis),
         --hash (hash ids before they become Redis keys, as the backend does), --limit N (first N rows).
Writes <docs>/results_feature_parity.md.
"""
import argparse
import hashlib
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "ml", "features"))
from config import load_config, path, split_masks  # noqa: E402
from live_features import B_FEATURES, C_FEATURES, OUT_FEATURE, LiveFeatureStore, connect, rows  # noqa: E402

TOL = 1e-6                                   # relative tolerance ("match within rounding")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redis-url", default=None)
    ap.add_argument("--hash", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    raw = pd.read_csv(path("data", "raw"), parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if a.limit:
        raw = raw.head(a.limit)
    offline = pd.read_csv(path("data", "features"))
    track_out = "user_vpa" in raw.columns
    feats = B_FEATURES + C_FEATURES + ([OUT_FEATURE] if track_out else [])
    missing = [f for f in feats if f not in offline.columns]
    if missing:
        sys.exit(f"features.csv has no {missing} - rebuild it for this config first")

    client, backend = connect(a.redis_url)
    if backend.startswith("redis"):
        client.select(int(client.connection_pool.connection_kwargs.get("db", 0)))
    key_fn = (lambda x: hashlib.sha256(str(x).encode()).hexdigest()[:24]) if a.hash else str
    store = LiveFeatureStore(client, key_fn=key_fn, track_out=track_out)
    cleared = store.clear()

    live, read_ms, write_ms = [], [], []
    for txn in rows(raw):
        t0 = time.perf_counter()
        f, mx = store._read(txn)
        t1 = time.perf_counter()
        store.update_features(txn, max_amt=mx)
        t2 = time.perf_counter()
        live.append(f)
        read_ms.append((t1 - t0) * 1000)
        write_ms.append((t2 - t1) * 1000)
    live = pd.DataFrame(live)[feats]
    live.insert(0, "txn_id", raw.txn_id.values)

    m = live.merge(offline[["txn_id"] + feats], on="txn_id", suffixes=("_live", "_off"))
    assert len(m) == len(raw), "txn ids do not line up"
    _, _, test = split_masks(raw.timestamp)
    in_test = raw.txn_id[test.values].values
    rep_rows, total_bad, bad_examples = [], 0, []
    for f in feats:
        x, y = m[f"{f}_live"].astype(float).values, m[f"{f}_off"].astype(float).values
        diff = np.abs(x - y)
        bad = diff > TOL * np.maximum(1.0, np.abs(y))
        bad_test = bad & m.txn_id.isin(in_test).values
        total_bad += int(bad.sum())
        rep_rows.append([f, int(bad.sum()), int(bad_test.sum()), f"{diff.max():.2e}"])
        for i in np.where(bad)[0][:2]:
            bad_examples.append(f"{m.txn_id.iloc[i]} {f}: live {x[i]} vs offline {y[i]}")

    rd, wr = np.array(read_ms), np.array(write_ms)
    verdict = "PASS" if total_bad == 0 else "FAIL"
    cfg = os.environ.get("UPI_CONFIG", "config.yaml")
    table = "\n".join(["| feature | mismatches (all rows) | mismatches (test period) | max abs difference |",
                       "|---|---|---|---|"] + [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |" for r in rep_rows])
    rep = f"""# Feature parity: offline features.csv vs live Redis feature store - {verdict}

Script: `ml/evaluation/feature_parity.py` | config: `{cfg}` | data: `{load_config()['data']['raw']}` |
store: {backend}{' | ids hashed' if a.hash else ''} | started from an empty store ({cleared} old keys removed).

Every one of the {len(raw):,} transactions was replayed in time order. For each one the live store returned the
features **before** the payment was recorded (what the API sees at check time), and each value was compared with
the offline table the models were trained on. Tolerance: relative {TOL:g}.

**Result: {total_bad} mismatching values out of {len(raw) * len(feats):,} ({len(feats)} features x {len(raw):,} rows).**
The {int(test.sum()):,} test-period rows are included.

{table}

## Speed of the store ({backend.split(' ')[0]})
| step | mean ms | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|
| get_features (read, 1 pipeline) | {rd.mean():.3f} | {np.percentile(rd, 50):.3f} | {np.percentile(rd, 95):.3f} | {np.percentile(rd, 99):.3f} |
| update_features (write, 1 pipeline) | {wr.mean():.3f} | {np.percentile(wr, 50):.3f} | {np.percentile(wr, 95):.3f} | {np.percentile(wr, 99):.3f} |

{"With fakeredis the store runs inside the Python process, so these times leave out the network; a real Redis on "
 "the same machine adds roughly 0.1-0.3 ms per pipeline (one round trip each)." if backend.startswith("fakeredis") else
 "Measured against a real Redis server (one network round trip per pipeline)."}
"""
    if bad_examples:
        rep += "\n## First mismatches\n" + "\n".join(f"- {e}" for e in bad_examples[:10]) + "\n"
    out = os.path.join(path("out", "docs"), "results_feature_parity.md")
    open(out, "w", encoding="utf-8").write(rep)
    print(rep)
    print("saved", out)
    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
