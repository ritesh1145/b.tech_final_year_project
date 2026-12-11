"""
make_paper_figures.py - figures 2-4 of the IEEE paper, drawn from the current models and result files.

  Fig. 2  test PR-AUC by feature set, v2 and v3 (5-seed means from docs/results.md, docs/v3/results.md,
          results_fusion.md and results_precheck.md)
  Fig. 3  recall per fraud pattern on the v3 test period for the A, A+B and A+B+C XGBoost models
          (retrained here with the tuned settings of config_v3.yaml, mean over seeds 42-46,
          threshold chosen on the validation days)
  Fig. 4  SHAP reasons of the deployed v3 full-context model for one impersonation (C4) payment

Run from the repo root:  python docs/paper/make_paper_figures.py      (about 2 minutes)
Writes docs/paper/figures/fig2_prauc.png, fig3_recall.png, fig4_shap.png
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("UPI_CONFIG", "config_v3.yaml")
os.environ["STORAGE"] = "memory"
os.environ["FEATURE_STORE_PRELOAD"] = "0"
os.environ["GRAPH_SCORE"] = "0"
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "ml"))

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 13, "axes.spines.top": False, "axes.spines.right": False})

# ---------------- Fig. 2 ----------------
labels = ["SMS only\n(A)", "+ history\n(A+B)", "+ graph\n(A+B+C)", "+ GNN\nfusion", "Pre-pay\n(no SMS)"]
v2 = [0.928, 0.975, 0.993, 0.993, 0.973]
v3 = [0.636, 0.702, 0.753, 0.763, 0.713]
x = np.arange(len(labels)); w = 0.38
fig, ax = plt.subplots(figsize=(9.4, 6.2))
b1 = ax.bar(x - w / 2, v2, w, color="#9db7d5", edgecolor="#333", label="Dataset v2 (15k, 90 days)")
b2 = ax.bar(x + w / 2, v3, w, color="#2e5e8a", edgecolor="#333", label="Dataset v3 (30k, 180 days, 2% noise)")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.012, f"{r.get_height():.3f}", ha="center", fontsize=12)
ax.set_ylim(0.5, 1.06); ax.set_ylabel("Test PR-AUC (mean of 5 seeds)", fontsize=16)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=14)
ax.yaxis.grid(True, color="#ddd"); ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=False, fontsize=13)
fig.tight_layout(); fig.savefig(OUT / "fig2_prauc.png", dpi=200); plt.close(fig)
print("fig2 done")

# ---------------- Fig. 3 ----------------
from sklearn.metrics import precision_recall_curve  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402
from config import load_config, path, split_masks, xgb_params  # noqa: E402

df = pd.read_csv(path("data", "features"), parse_dates=["timestamp"])
TR, VA, TE = split_masks(df["timestamp"])
train, val, test = df[TR], df[VA], df[TE]
A = [c for c in df if c.startswith("a_")]; B = [c for c in df if c.startswith("b_")]; C = [c for c in df if c.startswith("g_")]
SETS = {"SMS only (A)": A, "+ history (A+B)": A + B, "+ graph (A+B+C)": A + B + C}
spw = (train.is_fraud == 0).sum() / (train.is_fraud == 1).sum()
rec = {}
for name, feats in SETS.items():
    per_seed = []
    for seed in load_config()["seeds"]:
        m = XGBClassifier(**xgb_params("full"), scale_pos_weight=spw, eval_metric="aucpr", n_jobs=-1, random_state=seed)
        m.fit(train[feats], train.is_fraud)
        pv, pt = m.predict_proba(val[feats])[:, 1], m.predict_proba(test[feats])[:, 1]
        pr, rc, th = precision_recall_curve(val.is_fraud, pv)
        thr = th[int(np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)))]
        t = test.assign(pred=(pt >= thr).astype(int))
        per_seed.append(t[t.is_fraud == 1].groupby("fraud_scenario").pred.mean())
    rec[name] = pd.concat(per_seed, axis=1).mean(axis=1)
    print("fig3", name, "done")
counts = test[test.is_fraud == 1].fraud_scenario.value_counts()
r = pd.DataFrame(rec)
r = r[~r.index.str.startswith("Legit")]                      # label-noise rows, not fraud patterns
r = r.sort_values("+ graph (A+B+C)")
r.to_csv(OUT / "fig3_recall.csv")
names = [f"{s.replace('Stealth Fraud', 'Stealth / impersonation').capitalize().replace('Qr ', 'QR ')} ({counts[s]})"
         for s in r.index]
fig, ax = plt.subplots(figsize=(10, 8.6))
y = np.arange(len(r)); h = 0.27
styles = [("SMS only (A)", "#dddddd", "//"), ("+ history (A+B)", "#8c8c8c", None), ("+ graph (A+B+C)", "#2b2b2b", None)]
for k, (col, color, hatch) in enumerate(styles):
    ax.barh(y + (1 - k) * h, r[col], h, color=color, hatch=hatch, edgecolor="#333", label=col)
ax.set_yticks(y); ax.set_yticklabels([n[0].upper() + n[1:] for n in names], fontsize=14)
ax.set_xlim(0, 1.0); ax.set_xlabel("Recall on v3 test-period fraud (mean of 5 seeds)", fontsize=15)
ax.xaxis.grid(True, color="#ccc"); ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.07), ncol=3, frameon=False, fontsize=13)
fig.tight_layout(); fig.savefig(OUT / "fig3_recall.png", dpi=200); plt.close(fig)

# ---------------- Fig. 4 ----------------
from services.ml_service import SERVICE  # noqa: E402
tids = test[(test.fraud_scenario == "Stealth Fraud") & (test.is_fraud == 1)].txn_id.tolist()
best = None
for tid in tids:
    X = SERVICE.feat.loc[[tid], SERVICE.full["features"]]
    p, factors, base, band, _ = SERVICE._explain("full", X)
    if band == "High" and (best is None or p > best[1]):
        best = (tid, p, factors, base)
tid, p, factors, base = best
fac = list(reversed(factors))
fig, ax = plt.subplots(figsize=(10, 4.2))
vals = [f.impact for f in fac]
ax.barh(range(len(fac)), vals, color=["#c0392b" if v > 0 else "#27884a" for v in vals], height=0.62)
for i, v in enumerate(vals):
    ax.text(v + (0.04 if v > 0 else -0.04), i, f"{v:+.2f}", va="center", ha="left" if v > 0 else "right", fontsize=13)
ax.set_yticks(range(len(fac))); ax.set_yticklabels([f.description for f in fac], fontsize=13)
ax.axvline(0, color="#333", lw=1)
lo, hi = min(vals + [0]), max(vals + [0])
ax.set_xlim(lo - 0.5 if lo < 0 else -0.3, hi + 0.5)
ax.set_xlabel(f"SHAP contribution (log-odds); base value {base:.3f}, risk {p:.0%} (High)", fontsize=13)
fig.tight_layout(); fig.savefig(OUT / "fig4_shap.png", dpi=200); plt.close(fig)
print("fig4 txn", tid, f"p={p:.3f}")
