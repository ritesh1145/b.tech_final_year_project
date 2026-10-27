"""
evidence_parity.py - the indexed graph evidence (EventIndex.build, used by the API) must give exactly the
same output as the full-table scan (build_evidence) on every test-period transaction, and be faster.

Run:  python ml/evaluation/evidence_parity.py            (v2, default config.yaml)
      UPI_CONFIG=config_v3.yaml python ml/evaluation/evidence_parity.py
Exit code 1 if any transaction differs.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "graph"))
from evidence import EventIndex, build_evidence, load_events  # noqa: E402
from config import path, split_label, split_masks  # noqa: E402


def main():
    df = load_events()
    t0 = time.perf_counter()
    index = EventIndex(df)
    build_s = time.perf_counter() - t0
    ids = df.index[split_masks(df.timestamp)[2]]

    slow, fast, bad = [], [], []
    for tid in ids:
        t0 = time.perf_counter()
        a = build_evidence(df, tid)
        t1 = time.perf_counter()
        b = index.build(tid)
        t2 = time.perf_counter()
        slow.append((t1 - t0) * 1000)
        fast.append((t2 - t1) * 1000)
        if a != b:
            bad.append(tid)

    def s(x):
        return f"mean {np.mean(x):.2f} ms, p95 {np.percentile(x, 95):.2f} ms"
    print(f"{path('data', 'raw')} | {split_label(df.timestamp)}")
    print(f"index build: {build_s * 1000:.0f} ms for {len(df):,} rows")
    print(f"test transactions: {len(ids):,} | identical output: {len(ids) - len(bad):,} | different: {len(bad)}")
    print(f"full scan  : {s(slow)}")
    print(f"indexed    : {s(fast)}  ({np.mean(slow) / np.mean(fast):.0f}x faster)")
    if bad:
        print("first differences:", bad[:10])
        sys.exit(1)


if __name__ == "__main__":
    main()
