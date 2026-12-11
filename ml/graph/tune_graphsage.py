"""
tune_graphsage.py - small GraphSAGE tuning run: hidden size, layers, neighbours per node, learning rate.

Same data, snapshot protocol and training loop as train_graphsage.py. One factor is changed at a time from the
current settings (config gnn: section, defaults hidden 64 / 2 layers / all neighbours / lr 0.005), then one run
combines the best value of every factor. Each setting is trained with the first two config seeds; the choice is the
highest mean VALIDATION PR-AUC, adopted only if it beats the current settings by more than their seed std (test
PR-AUC is shown for information only and is not used to choose).
"neighbours" = GraphSAGE neighbour sampling: every node keeps at most k neighbours in each daily snapshot.

Run:  UPI_CONFIG=config_v3.yaml python ml/graph/tune_graphsage.py
Out:  <docs>/results_gnn_tuning.md (with the gnn: block to put in the config if a setting wins);
      then re-run train_graphsage.py and the scripts after it (ml/run_all.py) to use it.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import load_config, path, split_days  # noqa: E402
from train_graphsage import day_tensors, gnn_params, load, run, snapshot  # noqa: E402

GRID = {"hid": [32, 64, 128], "layers": [1, 2, 3], "max_nb": [None, 10, 25], "lr": [0.002, 0.005, 0.01]}
NAMES = {"hid": "hidden size", "layers": "layers", "max_nb": "neighbours per node", "lr": "learning rate"}


def main(epochs=40):
    seeds = load_config()["seeds"][:2]
    base = gnn_params()
    df, n_nodes, sizes = load()
    n_days = split_days(df.timestamp)[2]
    tens = {d: day_tensors(df, d) for d in range(n_days)}
    snaps = {}

    def graphs(k):
        if k not in snaps:
            snaps[k] = {d: snapshot(df, n_nodes, sizes, d, k) for d in range(n_days)}
        return snaps[k]

    def evaluate(p):
        out = []
        for s in seeds:
            t = time.time()
            _, _, m, (iv, pv, it, pt) = run(df, graphs(p["max_nb"]), tens, s, epochs, True, params=p)
            out.append({"val": average_precision_score(df.is_fraud.values[iv], pv), "test": m["PR_AUC"],
                        "s": time.time() - t})
        r = {k: np.array([o[k] for o in out]) for k in out[0]}
        print(p, f"val {r['val'].mean():.4f} test {r['test'].mean():.4f}", flush=True)
        return r

    rows, done = [], {}

    def key(p):
        return tuple(p[k] for k in GRID)

    def add(p, label):
        if key(p) not in done:
            done[key(p)] = evaluate(p)
        r = done[key(p)]
        rows.append({"run": label, **{NAMES[k]: p[k] or "all" for k in GRID},
                     "val PR-AUC": f"{r['val'].mean():.3f} ± {r['val'].std():.3f}",
                     "test PR-AUC": f"{r['test'].mean():.3f} ± {r['test'].std():.3f}",
                     "s per run": f"{r['s'].mean():.0f}", "_val": r["val"].mean(), "_p": dict(p)})

    add(base, "current")
    best_of = {}
    for k, values in GRID.items():
        scores = {}
        for v in values:
            p = {**base, k: v}
            if v != base[k]:
                add(p, f"{NAMES[k]} = {v or 'all'}")
            scores[v] = done[key(p)]["val"].mean()
        best_of[k] = max(scores, key=scores.get)
    combined = {**base, **best_of}
    add(combined, "best value of each factor")
    t = pd.DataFrame(rows).drop_duplicates("run")
    best = t.loc[t._val.idxmax()]
    cur = done[key(base)]["val"]
    gain = best._val - cur.mean()
    # same rule as the retraining gate: a setting replaces the current one only if its validation gain is
    # larger than the seed-to-seed std of the current setting
    win = best if best.run != "current" and gain > cur.std() else t.loc[t.run == "current"].iloc[0]
    chosen, changed = win._p, win.run != "current"
    rule = (f"Highest validation PR-AUC: {best.run} ({best['val PR-AUC']}), {gain:+.3f} over the current settings; "
            f"a setting is adopted only if the gain is larger than the std of the current setting "
            f"({cur.std():.3f}).")
    cols = ["run"] + [NAMES[k] for k in GRID] + ["val PR-AUC", "test PR-AUC", "s per run"]
    table = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + "\n".join(
        "| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in t.iterrows())
    yaml = "gnn:\n" + "\n".join(f"  {k}: {('null' if chosen[k] is None else chosen[k])}" for k in GRID)
    md = f"""# GraphSAGE tuning (validation PR-AUC)

Script: `ml/graph/tune_graphsage.py` | data: `{load_config()["data"]["raw"]}` | seeds {seeds} (mean ± std) | up to {epochs}
epochs with early stopping on validation PR-AUC, as in `train_graphsage.py`. One factor changed at a time from the
current settings, then the best value of every factor together. Chosen on **validation** PR-AUC only.

{table}

{rule}

**Chosen: {win.run}** (validation PR-AUC {win['val PR-AUC']}). {"Put this block in the config, then re-run train_graphsage.py and the steps after it:" if changed else "The current settings stay (config block for reference):"}

```yaml
{yaml}
```
"""
    open(f"{path('out', 'docs')}/results_gnn_tuning.md", "w", encoding="utf-8").write(md)
    print(md)


if __name__ == "__main__":
    main()
