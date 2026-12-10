"""
tune_xgb.py - tunes the XGBoost settings of the two risk models on the VALIDATION days (guide, Phase 4.1).

  full     : A+B+C features, all rows        -> xgb_abc.joblib, behind /api/analyze-txn
  precheck : payment-time features, payments -> xgb_precheck.joblib, behind /api/precheck

Random search: the current config settings plus N random ones from the grid below. Each candidate is trained
on the train days with every config seed and scored by validation PR-AUC (mean over seeds). The test days are
NOT used to choose; they are only reported for the chosen setting and the old one, so the gain is honest.
A candidate replaces the current setting only if its mean validation PR-AUC is higher by more than one
standard deviation across seeds; otherwise the current setting is kept (no tuning noise in the results).

Run from the repo root:  python ml/tune_xgb.py [--n 30] [--write]       (v3: UPI_CONFIG=config_v3.yaml ...)
Out:  <docs>/results_tuning.md; with --write the chosen settings go into the xgb: section of the config file.
Afterwards retrain: train_baselines.py, train_precheck_model.py (and fusion.py / evaluation/evaluate.py).
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import ROOT, load_config, path, split_masks, xgb_params  # noqa: E402
import train_precheck_model  # noqa: E402

GRID = dict(n_estimators=[200, 300, 500, 800], max_depth=[3, 4, 5, 6, 8], learning_rate=[0.03, 0.05, 0.08, 0.1],
            subsample=[0.7, 0.8, 1.0], colsample_bytree=[0.6, 0.8, 1.0], min_child_weight=[1, 3, 5],
            reg_lambda=[1, 3, 10])


def data(model):
    if model == "full":
        df = pd.read_csv(path("data", "features"), parse_dates=["timestamp"])
        feats = [c for c in df if c.startswith(("a_", "b_", "g_"))]
        tr, va, te = split_masks(df.timestamp)
        return df, feats, tr, va, te
    df, pay, feats = train_precheck_model.load()
    tr, va, te = split_masks(df.timestamp)
    return df, feats, tr & pay, va & pay, te & pay


def score(params, df, feats, tr, va, te, seeds):
    y = df.is_fraud
    spw = (y[tr] == 0).sum() / (y[tr] == 1).sum()
    val, test = [], []
    for s in seeds:
        m = XGBClassifier(**params, scale_pos_weight=spw, eval_metric="aucpr", n_jobs=-1, random_state=s)
        m.fit(df.loc[tr, feats], y[tr])
        val.append(average_precision_score(y[va], m.predict_proba(df.loc[va, feats])[:, 1]))
        test.append(average_precision_score(y[te], m.predict_proba(df.loc[te, feats])[:, 1]))
    return np.mean(val), np.std(val), np.mean(test), np.std(test)


def tune(model, n, rng, seeds):
    df, feats, tr, va, te = data(model)
    current = xgb_params(model)
    cands = [current] + [{k: v[rng.integers(len(v))] for k, v in GRID.items()} for _ in range(n)]
    rows = []
    for i, p in enumerate(cands):
        t0 = time.time()
        rows.append((p, *score(p, df, feats, tr, va, te, seeds)))
        print(f"  {model} {i + 1}/{len(cands)} val PR-AUC {rows[-1][1]:.4f} ({time.time() - t0:.0f}s) {p}")
    cur = rows[0]
    best = max(rows, key=lambda r: r[1])
    keep = best if best[1] - cur[1] > max(cur[2], best[2]) else cur
    return dict(model=model, rows=rows, current=cur, best=best, chosen=keep, changed=keep is not cur,
                n_rows=(int(tr.sum()), int(va.sum()), int(te.sum())))


def write_config(chosen):
    f = ROOT / os.environ.get("UPI_CONFIG", "config.yaml")
    text = f.read_text(encoding="utf-8")
    for model, p in chosen.items():
        body = "".join(f"    {k}: {v}\n" for k, v in p.items())
        pat = re.compile(rf"(\n  {model}:[^\n]*\n)((?:    [^\n]*\n)+)")
        assert pat.search(text), f"no xgb.{model} block in {f}"
        text = pat.sub(lambda m: m.group(1) + body, text, count=1)
    f.write_text(text, encoding="utf-8")
    print(f"wrote the chosen settings to {f.name}")


def fmt_p(p):
    return ", ".join(f"{k}={v}" for k, v in p.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="random candidates per model (plus the current one)")
    ap.add_argument("--write", action="store_true", help="put the chosen settings into the config file")
    ap.add_argument("--models", default="full,precheck")
    a = ap.parse_args()
    seeds = load_config()["seeds"]
    rng = np.random.default_rng(seeds[0])
    res = [tune(m, a.n, rng, seeds) for m in a.models.split(",")]

    parts = [f"# XGBoost tuning (validation PR-AUC, mean ± std over seeds {seeds})\n",
             f"Script: `ml/tune_xgb.py --n {a.n}`. Candidates: the current settings + {a.n} random settings from the grid "
             "below, per model. Chosen by validation PR-AUC only; a candidate replaces the current settings only if it "
             "is better by more than one standard deviation across seeds. Test PR-AUC is shown for the old and the "
             "chosen settings only, and was not used to choose.\n",
             "Grid: " + "; ".join(f"{k} {v}" for k, v in GRID.items()) + ".\n"]
    for r in res:
        cur, best, ch = r["current"], r["best"], r["chosen"]
        parts.append(f"\n## {r['model']} model ({r['n_rows'][0]:,} train / {r['n_rows'][1]:,} validation / "
                     f"{r['n_rows'][2]:,} test rows)\n")
        parts.append("| setting | validation PR-AUC | test PR-AUC |\n|---|---|---|")
        parts.append(f"| current: {fmt_p(cur[0])} | {cur[1]:.4f} ± {cur[2]:.4f} | {cur[3]:.4f} ± {cur[4]:.4f} |")
        parts.append(f"| best found: {fmt_p(best[0])} | {best[1]:.4f} ± {best[2]:.4f} | {best[3]:.4f} ± {best[4]:.4f} |")
        verdict = ("**Chosen: the best found setting.**" if r["changed"] else
                   "**Kept the current setting**: the best found is not better by more than one standard deviation.")
        parts.append(f"\n{verdict}\n\nTop 5 by validation PR-AUC:\n\n| # | setting | validation PR-AUC |\n|---|---|---|")
        for i, row in enumerate(sorted(r["rows"], key=lambda x: -x[1])[:5], 1):
            parts.append(f"| {i} | {fmt_p(row[0])} | {row[1]:.4f} ± {row[2]:.4f} |")
    rep = "\n".join(parts) + "\n"
    open(f"{path('out', 'docs')}/results_tuning.md", "w", encoding="utf-8").write(rep)
    print(rep)
    if a.write:
        write_config({r["model"]: r["chosen"][0] for r in res})


if __name__ == "__main__":
    main()
