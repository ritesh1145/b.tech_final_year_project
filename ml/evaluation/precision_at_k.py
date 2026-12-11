"""
precision_at_k.py - Experiment E: if an analyst can only look at the top k flagged transactions, how many are fraud?

precision@k = share of fraud among the k test transactions with the highest score (k = 10, 50, 100, 500).
Models, on the TEST days of the usual time split, one run per config seed:
  XGBoost (A+B+C)       full model, same settings as xgb_abc (config xgb.full)
  GraphSAGE             gnn_prob_s<seed> from gnn_preds.csv (graph/train_graphsage.py)
  Fused                 w * XGBoost + (1 - w) * GraphSAGE, w chosen on validation PR-AUC (as ml/fusion.py)
and the same three for the pre-payment model (payments only, config xgb.precheck), the one the app shows before paying.
Ranking uses the uncalibrated scores (isotonic calibration only creates ties). Ties at the k-th place are
broken by transaction order, so the number is exact and repeatable.

Run:  python ml/evaluation/precision_at_k.py          (UPI_CONFIG=config_v3.yaml for v3)
Out:  <docs>/results_precision_at_k.md
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import load_config, path, split_label, xgb_params  # noqa: E402
import fusion_live as fl  # noqa: E402
import train_precheck_model as tpm  # noqa: E402

KS = [10, 50, 100, 500]


def p_at_k(y, s, k):
    order = np.argsort(-np.asarray(s), kind="stable")[:k]
    return float(np.asarray(y)[order].mean())


def run(kind):
    if kind == "precheck":
        df, feats, tr, va, te = fl.precheck_rows()
        spw = (df.is_fraud[tr] == 0).sum() / (df.is_fraud[tr] == 1).sum()
        make = lambda s: tpm.make(s, spw)  # noqa: E731
    else:
        df, tr, va, te = fl.full_rows()
        feats = joblib.load(f"{fl.MODELS}/xgb_abc.joblib")["features"]
        spw = (df.is_fraud[tr] == 0).sum() / (df.is_fraud[tr] == 1).sum()
        make = lambda s: XGBClassifier(**xgb_params("full"), scale_pos_weight=spw, eval_metric="aucpr",  # noqa: E731
                                       n_jobs=-1, random_state=s)
    y_va, y_te = df.is_fraud[va].values, df.is_fraud[te].values
    rows = []
    for s in load_config()["seeds"]:
        m = make(s).fit(df.loc[tr, feats], df.is_fraud[tr])
        x_va, x_te = m.predict_proba(df.loc[va, feats])[:, 1], m.predict_proba(df.loc[te, feats])[:, 1]
        g_va, g_te = df.loc[va, f"gnn_prob_s{s}"].values, df.loc[te, f"gnn_prob_s{s}"].values
        w = fl.best_weight(y_va, x_va.astype(np.float64), g_va)
        for name, sc in [("XGBoost", x_te), ("GraphSAGE", g_te), ("Fused", w * x_te + (1 - w) * g_te)]:
            rows.append({"seed": s, "model": name, "w": w, **{f"P@{k}": p_at_k(y_te, sc, k) for k in KS}})
        print(f"{kind} seed {s} done (w {w:.1f})", flush=True)
    return pd.DataFrame(rows), int(te.sum()), int(y_te.sum())


def deployed(kind):
    """How the deployed API fusion (ml/fusion_live.py) relates to the rows above."""
    f = f"{fl.MODELS}/fusion_{kind}.joblib"
    if not os.path.exists(f):
        return "No deployed fusion file (run ml/fusion_live.py)."
    b = joblib.load(f)
    return (f"Deployed in the API (`fusion_{kind}.joblib`, {b['version']}): w = {b['w']:.1f} with GraphSAGE seed "
            f"{b['gnn_seed']}, the same w as the seed-{b['gnn_seed']} row here.")


def table(r, n_fraud):
    cols = [f"P@{k}" for k in KS]
    out = "| model | " + " | ".join(f"precision@{k}" for k in KS) + " |\n|---" + "|---" * len(KS) + "|\n"
    out += "| best possible (all fraud first) | " + " | ".join(f"{min(1.0, n_fraud / k):.3f}" for k in KS) + " |\n"
    for name in ["XGBoost", "GraphSAGE", "Fused"]:
        g = r[r.model == name]
        out += f"| {name} | " + " | ".join(f"{g[c].mean():.3f} ± {g[c].std(ddof=0):.3f}" for c in cols) + " |\n"
    return out


def main():
    res = {k: run(k) for k in ("full", "precheck")}
    df = pd.read_csv(path("data", "features"), parse_dates=["timestamp"])
    seeds = load_config()["seeds"]
    md = f"""# Experiment E - precision@k (top-k review list)

Script: `ml/evaluation/precision_at_k.py` | data: `{load_config()["data"]["raw"]}` | {split_label(df.timestamp)} |
mean ± std over seeds {seeds}. precision@k = share of fraud among the k test transactions with the highest score.
Fused = w x XGBoost + (1 - w) x GraphSAGE with w chosen on validation PR-AUC (per seed).
"""
    for kind, title in [("full", "Full model (all transactions, SMS + history + graph features)"),
                        ("precheck", "Pre-payment model (payments only, what the app shows before paying)")]:
        r, n, nf = res[kind]
        ws = r[r.model == "Fused"].w.tolist()
        md += f"""
## {title}
Test transactions: {n:,}, of which fraud: {nf:,} ({nf / n:.1%}; precision of a random list).
Fusion weight w per seed: {", ".join(f"{w:.1f}" for w in ws)}. {deployed(kind)}

{table(r, nf)}"""
    out = f"{path('out', 'docs')}/results_precision_at_k.md"
    open(out, "w", encoding="utf-8").write(md)
    print(md)


if __name__ == "__main__":
    main()
