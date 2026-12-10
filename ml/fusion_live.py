"""
fusion_live.py - the GraphSAGE fusion used by the API (precheck and analyze-txn), fitted and saved next to the models.

Same fusion as ml/fusion.py: p = w * p_xgb + (1 - w) * p_gnn, with the XGBoost weight w chosen on the VALIDATION
days by PR-AUC (w = 0, 0.1, ..., 1). The API needs a calibrated score and Low / Medium / High bands, so the fused
score is then calibrated with isotonic regression on the validation days and its thresholds come from the shared
rule in ml/risk.py, exactly like the precheck model alone (train_precheck_model.py). Nothing is fitted on test.

  precheck : xgb_precheck.joblib (payments only) + GraphSAGE  -> <models>/fusion_precheck.joblib
  full     : xgb_abc.joblib (all rows, needs the SMS) + GraphSAGE -> <models>/fusion_full.joblib

The GraphSAGE score is graphsage.pt (trained with the first config seed); its offline predictions are the
gnn_prob_s<seed> column of gnn_preds.csv, and the API computes the same number live (ml/graph/live_score.py,
GraphScorer; ml/evaluation/precheck_check.py checks they agree). For the "before vs after" table every config seed
is run: XGBoost with that seed + GraphSAGE with that seed.

Run from the repo root (after train_precheck_model.py, train_baselines.py and graph/train_graphsage.py):
    python ml/fusion_live.py              UPI_CONFIG=config_v3.yaml python ml/fusion_live.py
Writes <models>/fusion_precheck.joblib, <models>/fusion_full.joblib, <docs>/results_live_graph.md
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import load_config, path, risk_rule, split_label, split_masks, xgb_params  # noqa: E402
from risk import thresholds  # noqa: E402
import train_precheck_model as tpm  # noqa: E402

SEEDS = load_config()["seeds"]
MODELS, DOCS = path("out", "models"), path("out", "docs")
WEIGHTS = np.linspace(0, 1, 11)


def best_weight(y_val, px_val, pg_val):
    """XGBoost weight w with the highest validation PR-AUC (ties -> larger w), as in ml/fusion.py."""
    return float(max((average_precision_score(y_val, w * px_val + (1 - w) * pg_val), w) for w in WEIGHTS)[1])


def calibrated(y_val, s_val, s_te):
    """Isotonic calibration and risk.py thresholds, both fitted on validation."""
    cal = IsotonicRegression(out_of_bounds="clip").fit(s_val, y_val)
    t = thresholds(y_val, cal.predict(s_val))
    return cal, t, cal.predict(s_te)


def metrics(y, p, t):
    hi, me = (p >= t["high"]).astype(int), (p >= t["medium"]).astype(int)
    return dict(PR_AUC=average_precision_score(y, p), ROC_AUC=roc_auc_score(y, p),
                Precision_High=precision_score(y, hi, zero_division=0), Recall_High=recall_score(y, hi),
                Precision_Medium=precision_score(y, me, zero_division=0), Recall_Medium=recall_score(y, me),
                Alert_rate=float(me.mean()))


def fit(y_va, x_va, g_va, y_te, x_te, g_te):
    """XGBoost alone vs fused, both calibrated on validation. Returns (before, after, fusion dict).
    Everything in float64: isotonic regression fitted on float32 and float64 copies of the same scores gives slightly
    different steps, and with w = 1 the fused row must equal the XGBoost row exactly."""
    x_va, g_va, x_te, g_te = (np.asarray(a, dtype=np.float64) for a in (x_va, g_va, x_te, g_te))
    _, t0, p0 = calibrated(y_va, x_va, x_te)
    w = best_weight(y_va, x_va, g_va)
    cal, t1, p1 = calibrated(y_va, w * x_va + (1 - w) * g_va, w * x_te + (1 - w) * g_te)
    return metrics(y_te, p0, t0), metrics(y_te, p1, t1), dict(w=w, calibrator=cal, thresholds=t1)


def precheck_rows():
    df, pay, feats = tpm.load()
    g = pd.read_csv(path("data", "gnn_preds"))
    df = df.merge(g, on="txn_id", how="left")
    tr, va, te = split_masks(df.timestamp)
    return df, feats, tr & pay, va & pay, te & pay


def full_rows():
    df = pd.read_csv(path("data", "features"), parse_dates=["timestamp"])
    df = df.merge(pd.read_csv(path("data", "gnn_preds")), on="txn_id", how="left")
    tr, va, te = split_masks(df.timestamp)
    return df, tr, va, te


def run(kind):
    """Per-seed before/after metrics, plus the deployed fusion (saved model + GraphSAGE of the first seed)."""
    if kind == "precheck":
        df, feats, tr, va, te = precheck_rows()
        bundle = joblib.load(f"{MODELS}/xgb_precheck.joblib")
        spw = (df.is_fraud[tr] == 0).sum() / (df.is_fraud[tr] == 1).sum()
        make = lambda s: tpm.make(s, spw)  # noqa: E731
        version = bundle["version"]
    else:
        df, tr, va, te = full_rows()
        bundle = joblib.load(f"{MODELS}/xgb_abc.joblib")
        feats = bundle["features"]
        spw = (df.is_fraud[tr] == 0).sum() / (df.is_fraud[tr] == 1).sum()
        make = lambda s: XGBClassifier(**xgb_params("full"), scale_pos_weight=spw, eval_metric="aucpr",  # noqa: E731
                                       n_jobs=-1, random_state=s)
        version = "xgboost-full-v1"
    y_va, y_te = df.is_fraud[va].values, df.is_fraud[te].values
    before, after, ws = [], [], []
    for s in SEEDS:
        m = make(s).fit(df.loc[tr, feats], df.is_fraud[tr])
        g = f"gnn_prob_s{s}"
        b, a, f = fit(y_va, m.predict_proba(df.loc[va, feats])[:, 1], df.loc[va, g].values,
                      y_te, m.predict_proba(df.loc[te, feats])[:, 1], df.loc[te, g].values)
        before.append(b); after.append(a); ws.append(f["w"])
        print(f"{kind} seed {s}: PR-AUC {b['PR_AUC']:.3f} -> {a['PR_AUC']:.3f} (w {f['w']:.1f})", flush=True)

    model, g = bundle["model"], f"gnn_prob_s{SEEDS[0]}"
    x_va = model.predict_proba(df.loc[va, feats].to_numpy(dtype=np.float32))[:, 1]
    x_te = model.predict_proba(df.loc[te, feats].to_numpy(dtype=np.float32))[:, 1]
    b, a, f = fit(y_va, x_va, df.loc[va, g].values, y_te, x_te, df.loc[te, g].values)
    saved = dict(kind=kind, version=f"{version}+graphsage", xgb_version=version, gnn_seed=SEEDS[0],
                 w=f["w"], calibrator=f["calibrator"], thresholds={"medium": f["thresholds"]["medium"],
                                                                    "high": f["thresholds"]["high"]},
                 threshold_rule=f["thresholds"], test_before=b, test_after=a)
    joblib.dump(saved, f"{MODELS}/fusion_{kind}.joblib")
    n = dict(train=int(tr.sum()), val=int(va.sum()), test=int(te.sum()), fraud=float(y_te.mean()))
    return before, after, ws, saved, n


def table(before, after):
    cols = ["PR_AUC", "ROC_AUC", "Precision_High", "Recall_High", "Precision_Medium", "Recall_Medium", "Alert_rate"]
    head = "| Model | " + " | ".join(c.replace("_", " ") for c in cols) + " |\n|---" + "|---" * len(cols) + "|\n"

    def row(name, runs):
        return f"| {name} | " + " | ".join(f"{np.mean([r[c] for r in runs]):.3f} ± {np.std([r[c] for r in runs]):.3f}"
                                           for c in cols) + " |"
    return head + row("XGBoost alone", before) + "\n" + row("XGBoost + GraphSAGE (fused)", after)


def deployed(s):
    t, b, a = s["thresholds"], s["test_before"], s["test_after"]
    return (f"w = {s['w']:.1f} (XGBoost) / {1 - s['w']:.1f} (GraphSAGE); fused-score thresholds Medium >= "
            f"{t['medium']:.3f}, High >= {t['high']:.3f}. Test PR-AUC {b['PR_AUC']:.3f} -> {a['PR_AUC']:.3f}, recall at "
            f"High {b['Recall_High']:.3f} -> {a['Recall_High']:.3f}, share of checks >= Medium {b['Alert_rate']:.3f} -> "
            f"{a['Alert_rate']:.3f}.")


def main():
    pb, pa, pw, ps, pn = run("precheck")
    fb, fa, fw, fs, fn = run("full")
    rule = risk_rule()
    ts = pd.read_csv(path("data", "features"), usecols=["timestamp"], parse_dates=["timestamp"]).timestamp
    rep = f"""# Live GraphSAGE score fused into the API

{split_label(ts)}. Mean ± std over seeds {SEEDS}: for each seed, XGBoost trained with that seed and GraphSAGE
trained with that seed (`gnn_prob_s<seed>` in gnn_preds.csv). Script: `ml/fusion_live.py`.

Fusion as in `ml/fusion.py`: fused = w x XGBoost + (1 - w) x GraphSAGE, w in 0, 0.1, ..., 1 chosen by validation
PR-AUC. Both rows are then calibrated with isotonic regression on the validation days and banded with the rule in
`ml/risk.py` (High = validation precision {rule['high_precision']}, Medium = validation recall {rule['medium_recall']}
with an alert budget of {rule['alert_budget']}), so the two rows are compared on equal terms. Test days only for the numbers.

## 1. Pre-payment check (`POST /api/precheck`, payments only)
{pn['train']:,} train / {pn['val']:,} validation / {pn['test']:,} test payments, {pn['fraud']:.1%} fraud in test.

{table(pb, pa)}

w chosen per seed: {", ".join(f"{w:.1f}" for w in pw)}.

**Deployed** (`fusion_precheck.joblib`, saved precheck model + GraphSAGE seed {SEEDS[0]}): {deployed(ps)}

## 2. Full-context check (`GET /api/analyze-txn`, every row, uses the SMS)
{fn['train']:,} train / {fn['val']:,} validation / {fn['test']:,} test rows, {fn['fraud']:.1%} fraud in test.

{table(fb, fa)}

w chosen per seed: {", ".join(f"{w:.1f}" for w in fw)}.

**Deployed** (`fusion_full.joblib`, saved xgb_abc + GraphSAGE seed {SEEDS[0]}): {deployed(fs)}

## How the API uses it
`backend/services/graph_service.py` `graph_score()` scores (user, payee, device, amount, time) with the cached
GraphSAGE embeddings of the graph before that day (`ml/graph/live_score.py`, `GraphScorer`) and the fusion above.
The risk score and band of `/api/precheck` and `/api/analyze-txn` are then the fused, calibrated score and its
thresholds; the XGBoost-only score is kept in the response (`graph_score.xgb_score`). If torch or graphsage.pt is
missing, the embeddings for that day are not ready yet, or the graph score is slower than its budget, the check
falls back to the XGBoost-only score and thresholds, and `/api/health` (`graph_score`) says why and how often.
When the graph pushes the score up, one reason line says so. Agreement with the offline pipeline and latency:
`results_precheck_check.md`.
"""
    open(f"{DOCS}/results_live_graph.md", "w", encoding="utf-8").write(rep)
    print(rep)


if __name__ == "__main__":
    main()
