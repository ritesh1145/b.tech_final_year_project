"""
fusion.py - does GraphSAGE add anything to XGBoost?  (hybrid model + ablation)

p_fused = w * p_xgb + (1 - w) * p_gnn, with w and the decision threshold chosen on the
VALIDATION period only, then frozen for the test period. Same time split as everywhere.

Rows compared (3 seeds):
  XGBoost A+B+C           handcrafted history + graph features
  GraphSAGE               learned graph representation only
  XGBoost A+B             no handcrafted graph features
  XGBoost A+B + GraphSAGE  can the LEARNED graph replace the handcrafted graph features?
  XGBoost A+B+C + GraphSAGE the full hybrid

Run:  python ml/fusion.py            (needs data/processed/gnn_preds.csv from train_graphsage.py)
Out:  <out.docs>/results_fusion.md
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from xgboost import XGBClassifier

from config import load_config, path, split_masks

SEEDS = load_config()["seeds"]
df = pd.read_csv(path("data", "features"), parse_dates=["timestamp"])
g = pd.read_csv(path("data", "gnn_preds"))
df = df.merge(g, on="txn_id", how="left")
TR, VA, TE = split_masks(df.timestamp)
tr, va, te = df[TR], df[VA], df[TE]
A = [c for c in df if c.startswith("a_")]; B = [c for c in df if c.startswith("b_")]
C = [c for c in df if c.startswith("g_")]


def thr_f1(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    return float(th[int(np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)))])


def metrics(yv, pv, yt, pt):
    thr = thr_f1(yv, pv); yh = (pt >= thr).astype(int)
    return dict(PR_AUC=average_precision_score(yt, pt), ROC_AUC=roc_auc_score(yt, pt),
                Precision=precision_score(yt, yh), Recall=recall_score(yt, yh), F1=f1_score(yt, yh))


def xgb_probs(feats, seed):
    w = (tr.is_fraud == 0).sum() / (tr.is_fraud == 1).sum()
    m = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                      scale_pos_weight=w, eval_metric="aucpr", n_jobs=-1, random_state=seed)
    m.fit(tr[feats], tr.is_fraud)
    return m.predict_proba(va[feats])[:, 1], m.predict_proba(te[feats])[:, 1]


def fuse(pv_x, pt_x, pv_g, pt_g):
    best = max(((average_precision_score(va.is_fraud, w * pv_x + (1 - w) * pv_g), w)
                for w in np.linspace(0, 1, 11)))
    w = best[1]
    return w * pv_x + (1 - w) * pv_g, w * pt_x + (1 - w) * pt_g, w


rows = {k: [] for k in ["XGBoost A+B+C", "GraphSAGE", "XGBoost A+B",
                        "XGBoost A+B + GraphSAGE", "XGBoost A+B+C + GraphSAGE"]}
weights = {k: [] for k in rows}
yv, yt = va.is_fraud.values, te.is_fraud.values
last = {}
for s in SEEDS:
    gv, gt = va[f"gnn_prob_s{s}"].values, te[f"gnn_prob_s{s}"].values
    xv_abc, xt_abc = xgb_probs(A + B + C, s)
    xv_ab, xt_ab = xgb_probs(A + B, s)
    rows["XGBoost A+B+C"].append(metrics(yv, xv_abc, yt, xt_abc))
    rows["GraphSAGE"].append(metrics(yv, gv, yt, gt))
    rows["XGBoost A+B"].append(metrics(yv, xv_ab, yt, xt_ab))
    for name, (xv, xt) in {"XGBoost A+B + GraphSAGE": (xv_ab, xt_ab), "XGBoost A+B+C + GraphSAGE": (xv_abc, xt_abc)}.items():
        fv, ft, w = fuse(xv, xt, gv, gt)
        rows[name].append(metrics(yv, fv, yt, ft)); weights[name].append(w)
    print("seed", s, "done")

lines = ["| Model | PR_AUC | ROC_AUC | Precision | Recall | F1 | XGB weight w |", "|---|---|---|---|---|---|---|"]
for k, ms in rows.items():
    cells = []
    for m in ["PR_AUC", "ROC_AUC", "Precision", "Recall", "F1"]:
        v = np.array([x[m] for x in ms]); cells.append(f"{v.mean():.3f} ± {v.std():.3f}")
    w = f"{np.mean(weights[k]):.2f}" if weights[k] else "-"
    lines.append(f"| {k} | " + " | ".join(cells) + f" | {w} |")
rep = f"""# Hybrid fusion and ablation (time-based split, mean ± std over {len(SEEDS)} seeds)

Fusion weight w and the threshold are chosen on the validation period and frozen for the test period.

{chr(10).join(lines)}

Reading guide
- `XGBoost A+B + GraphSAGE` vs `XGBoost A+B`: does the learned graph add value when handcrafted graph features are absent?
- `XGBoost A+B+C + GraphSAGE` vs `XGBoost A+B+C`: does it add anything on top of the handcrafted graph features?
"""
open(f"{path('out', 'docs')}/results_fusion.md", "w", encoding="utf-8").write(rep)
print(rep)
