"""
train_baselines.py - time-aware baselines, feature-group ablation, imbalance comparison.

Split (by TIME, never random): fractions from config.yaml (90 days -> 0-59 | 60-74 | 75-89).
Decision threshold is chosen on VALIDATION (best F1) and then frozen for the TEST set.
Writes docs/results.md, docs/results_*.csv and models/xgb_abc.joblib (used by the API/SHAP).

Run:  python ml/train_baselines.py
"""
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import load_config, path, split_masks, split_ranges

warnings.filterwarnings("ignore")
SEEDS = load_config()["seeds"]
MODELS, DOCS = path("out", "models"), path("out", "docs")
df = pd.read_csv(path("data", "features"), parse_dates=["timestamp"])
TR, VA, TE = split_masks(df["timestamp"])
train, val, test = df[TR], df[VA], df[TE]

A = [c for c in df if c.startswith("a_")]
B = [c for c in df if c.startswith("b_")]
C = [c for c in df if c.startswith("g_")]
SETS = {"A (SMS only)": A, "A+B (+history)": A + B, "A+B+C (+graph)": A + B + C}
ALL = A + B + C

print(f"train {len(train)} ({train.is_fraud.mean():.1%} fraud) | val {len(val)} ({val.is_fraud.mean():.1%}) | "
      f"test {len(test)} ({test.is_fraud.mean():.1%})")


def make(name, seed, spw):
    if name == "LogReg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                      class_weight="balanced_subsample", random_state=seed)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="aucpr",
                             n_jobs=-1, random_state=seed)
    return LGBMClassifier(n_estimators=300, learning_rate=0.08, num_leaves=31, subsample=0.8,
                          colsample_bytree=0.8, scale_pos_weight=spw, random_state=seed,
                          verbose=-1, n_jobs=-1)


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)
    return float(th[int(np.argmax(f1))])


def run(name, feats, seed, spw="auto", smote=False):
    Xtr, ytr = train[feats], train.is_fraud
    w = (ytr == 0).sum() / (ytr == 1).sum() if spw == "auto" else 1.0
    m = make(name, seed, w)
    if smote:
        from imblearn.over_sampling import SMOTE
        Xtr, ytr = SMOTE(random_state=seed).fit_resample(Xtr, ytr)
    m.fit(Xtr, ytr)
    pv, pt = m.predict_proba(val[feats])[:, 1], m.predict_proba(test[feats])[:, 1]
    thr = best_threshold(val.is_fraud, pv)
    yhat = (pt >= thr).astype(int)
    yt = test.is_fraud
    return m, thr, pt, dict(PR_AUC=average_precision_score(yt, pt), ROC_AUC=roc_auc_score(yt, pt),
                            Precision=precision_score(yt, yhat), Recall=recall_score(yt, yhat),
                            F1=f1_score(yt, yhat))


def table(rows):
    """rows: list of (label, [metric dicts across seeds]) -> DataFrame of 'mean ± std'."""
    out = []
    for label, ms in rows:
        d = {"Experiment": label}
        for k in ms[0]:
            v = np.array([m[k] for m in ms])
            d[k] = f"{v.mean():.3f} ± {v.std():.3f}"
        out.append(d)
    return pd.DataFrame(out)


def md(t):
    cols = list(t.columns)
    s = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    s += ["| " + " | ".join(str(x) for x in r) + " |" for r in t.values]
    return "\n".join(s)


# ---------------- 1. Model comparison (A+B+C) ----------------
main_rows = []
for name in ["LogReg", "RandomForest", "XGBoost", "LightGBM"]:
    main_rows.append((name, [run(name, ALL, s)[3] for s in SEEDS]))
    print("done", name)
t_models = table(main_rows)

# ---------------- 2. Feature-group ablation (XGBoost) ----------------
t_abl = table([(f"XGBoost / {k}", [run("XGBoost", f, s)[3] for s in SEEDS]) for k, f in SETS.items()])

# ---------------- 3. Imbalance handling (XGBoost, A+B+C) ----------------
t_imb = table([
    ("No weighting", [run("XGBoost", ALL, s, spw=1.0)[3] for s in SEEDS]),
    ("scale_pos_weight", [run("XGBoost", ALL, s)[3] for s in SEEDS]),
    ("SMOTE (train only)", [run("XGBoost", ALL, s, spw=1.0, smote=True)[3] for s in SEEDS]),
])

# ---------------- 4. Final model: per-scenario recall + latency + save ----------------
model, thr, pt, final = run("XGBoost", ALL, 42)
tt = test.copy(); tt["pred"] = (pt >= thr).astype(int)
scen = (tt[tt.is_fraud == 1].groupby("fraud_scenario").pred.agg(["count", "mean"])
        .rename(columns={"count": "n_test_frauds", "mean": "recall"}).round(3).reset_index())
fp = ((tt.is_fraud == 0) & (tt.pred == 1)).sum()
one = test[ALL].iloc[:1]
t0 = time.perf_counter()
for _ in range(200):
    model.predict_proba(one)
latency = (time.perf_counter() - t0) / 200 * 1000
joblib.dump({"model": model, "features": ALL, "threshold": thr}, f"{MODELS}/xgb_abc.joblib")

imp = pd.Series(model.feature_importances_.astype(float), index=ALL).sort_values(ascending=False).head(10).round(3)

# ---------------- write report ----------------
t_models.to_csv(f"{DOCS}/results_models.csv", index=False)
t_abl.to_csv(f"{DOCS}/results_ablation.csv", index=False)
t_imb.to_csv(f"{DOCS}/results_imbalance.csv", index=False)
scen.to_csv(f"{DOCS}/results_by_scenario.csv", index=False)
D_TR, D_VA, D_TE = split_ranges(df["timestamp"])
rep = f"""# Baseline results (time-based split)

Train: days {D_TR} ({len(train)} rows, {train.is_fraud.mean():.1%} fraud) | Validation: days {D_VA} ({len(val)}) | Test: days {D_TE} ({len(test)}, {test.is_fraud.mean():.1%} fraud).
Mean ± std over 3 seeds. Threshold chosen on validation, applied unchanged to test. Primary metric: PR-AUC.

## 1. Model comparison (features A+B+C)
{md(t_models)}

## 2. Feature-group ablation (XGBoost)
{md(t_abl)}

## 3. Imbalance handling (XGBoost, A+B+C)
{md(t_imb)}

## 4. Final XGBoost (seed 42): recall by fraud scenario on the test set
Threshold {thr:.3f} | false positives on test: {fp} legit transactions flagged | single-row latency: {latency:.2f} ms
{md(scen)}

## 5. Top-10 XGBoost features (gain importance)
{md(imp.reset_index().rename(columns={'index': 'feature', 0: 'importance'}).round(3))}
"""
open(f"{DOCS}/results.md", "w", encoding="utf-8").write(rep)
print(rep)
