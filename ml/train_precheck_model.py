"""
train_precheck_model.py - the model behind POST /api/precheck (guide, Phase 4).

A precheck runs BEFORE the user pays (QR code, payment link, collect request, typed payment), so there is no
transaction SMS yet. This model therefore uses only what is known at that moment:
  payment   : amount, log amount, hour, day of week, night flag, scam-looking payee name, UPI app
              (+ channel qr / link / collect / manual when the data has it - v3)
  history B : the 6 user-history features            } computed live by the Redis feature store
  graph C   : the 8 graph features (9 on v3)          } (ml/features/live_features.py, parity-checked)
It is trained on PAYMENTS only (rows with a payee; on v3 only debits and collect approvals).

Phase 4 steps from the guide:
  - same XGBoost settings and time split as train_baselines.py, 3 seeds for the metrics
  - isotonic calibration fitted on the validation days, so a score of 0.8 means ~80% of such checks are fraud
  - thresholds from validation: High = precision reaches 0.8, Medium = recall still >= 0.9
  - one bundle with model, calibrator, features, thresholds and a version name
Also trains the fraud-type classifier for these features (cat_precheck.joblib).

Run from the repo root:  python ml/train_precheck_model.py      (v3: UPI_CONFIG=config_v3.yaml ...)
Writes <models>/xgb_precheck.joblib, <models>/cat_precheck.joblib, <docs>/results_precheck.md
"""
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "categorize"))
from config import load_config, path, split_label, split_masks  # noqa: E402
from taxonomy import fraud_type  # noqa: E402

VERSION = "xgb-precheck-v1"
APPS = ["GPay", "PhonePe", "Paytm", "BHIM", "AmazonPay", "Cred"]
CHANNELS = ["qr", "link", "collect", "manual"]
PAY_A = ["a_amount", "a_log_amount", "a_hour", "a_dow", "a_is_night", "a_vpa_scam_word"] + [f"a_app_{a}" for a in APPS]
MODELS, DOCS = path("out", "models"), path("out", "docs")


def load():
    raw = pd.read_csv(path("data", "raw"), parse_dates=["timestamp"])
    feat = pd.read_csv(path("data", "features"), parse_dates=["timestamp"])
    extra = [c for c in ("txn_type", "channel", "fraud_type") if c in raw]
    df = feat.merge(raw[["txn_id", "receiver_vpa", "sms_text"] + extra], on="txn_id")
    df = df.sort_values("timestamp").reset_index(drop=True)
    pay = df.receiver_vpa.notna()
    if "txn_type" in df:
        pay &= df.txn_type.isin(["debit", "collect"])
    feats = PAY_A.copy()
    if "channel" in df:
        for c in CHANNELS:
            df[f"a_channel_{c}"] = (df.channel == c).astype(int)
        feats += [f"a_channel_{c}" for c in CHANNELS]
    feats += [c for c in df if c.startswith("b_")] + [c for c in df if c.startswith("g_")]
    if "fraud_type" not in df:
        df["fraud_type"] = [fraud_type(s, t) for s, t in zip(df.fraud_scenario, df.sms_text)]
    return df, pay, feats


def make(seed, spw):
    return XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                         scale_pos_weight=spw, eval_metric="aucpr", n_jobs=-1, random_state=seed)


def thresholds(y_val, p_val):
    """High = lowest score where validation precision reaches 0.8; Medium = highest score where recall >= 0.9."""
    pr, rc, th = precision_recall_curve(y_val, p_val)
    ok_p = np.where(pr[:-1] >= 0.8)[0]
    high = float(th[ok_p[0]]) if len(ok_p) else float(th[-1])
    ok_r = np.where(rc[:-1] >= 0.9)[0]
    medium = float(th[ok_r[-1]]) if len(ok_r) else float(th[0])
    return min(medium, high), high


def metrics(y, p, high, medium):
    yh, ym = (p >= high).astype(int), (p >= medium).astype(int)
    return dict(PR_AUC=average_precision_score(y, p), ROC_AUC=roc_auc_score(y, p),
                Precision_High=precision_score(y, yh, zero_division=0), Recall_High=recall_score(y, yh),
                F1_High=f1_score(y, yh), Recall_Medium=recall_score(y, ym),
                Alert_rate_Medium=float(ym.mean()))


def main():
    df, pay, feats = load()
    tr, va, te = split_masks(df.timestamp)
    tr, va, te = tr & pay, va & pay, te & pay
    y = df.is_fraud
    spw = (y[tr] == 0).sum() / (y[tr] == 1).sum()
    seeds = load_config()["seeds"]

    runs, keep = [], None
    for s in seeds:
        m = make(s, spw).fit(df.loc[tr, feats], y[tr])
        raw_va = m.predict_proba(df.loc[va, feats])[:, 1]
        cal = IsotonicRegression(out_of_bounds="clip").fit(raw_va, y[va])
        medium, high = thresholds(y[va], cal.predict(raw_va))
        p_te = cal.predict(m.predict_proba(df.loc[te, feats])[:, 1])
        runs.append(metrics(y[te], p_te, high, medium))
        if keep is None:
            keep = (m, cal, medium, high, p_te)

    # the full A+B+C model on the same payment rows, for comparison (needs the SMS, so it cannot run at precheck)
    full_feats = [c for c in df if c.startswith(("a_", "b_", "g_")) and not c.startswith("a_channel_")]
    full = make(seeds[0], spw).fit(df.loc[tr, full_feats], y[tr])
    full_ap = average_precision_score(y[te], full.predict_proba(df.loc[te, full_feats])[:, 1])

    m, cal, medium, high, p_te = keep
    one = df.loc[te, feats].iloc[:1].to_numpy(dtype=np.float32)
    m.set_params(n_jobs=1)
    t0 = time.perf_counter()
    for _ in range(300):
        cal.predict(m.predict_proba(one)[:, 1])
    latency = (time.perf_counter() - t0) / 300 * 1000

    bands = np.where(p_te >= high, "High", np.where(p_te >= medium, "Medium", "Low"))
    band_tab = pd.crosstab(pd.Series(bands, name="band"), y[te].rename("is_fraud").values).reindex(["Low", "Medium", "High"]).fillna(0)

    # fraud-type classifier on the same features (fraud payments, train + validation days)
    fr = df[pay & (y == 1) & (df.fraud_type != "none")]
    fr_tr = fr[~te[fr.index]]
    classes = sorted(fr.fraud_type.unique())
    enc = {c: i for i, c in enumerate(classes)}
    w = fr_tr.fraud_type.map(len(fr_tr) / (len(classes) * fr_tr.fraud_type.value_counts()))
    clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                        objective="multi:softprob", random_state=42, n_jobs=-1)
    clf.fit(fr_tr[feats], fr_tr.fraud_type.map(enc), sample_weight=w)
    fr_te = fr[te[fr.index]]
    cat_f1 = f1_score(fr_te.fraud_type, [classes[i] for i in clf.predict(fr_te[feats])], average="macro") if len(fr_te) else float("nan")

    joblib.dump({"model": m, "calibrator": cal, "features": feats, "version": VERSION,
                 "thresholds": {"medium": medium, "high": high},
                 "test_metrics": {k: float(v) for k, v in runs[0].items()}}, f"{MODELS}/xgb_precheck.joblib")
    joblib.dump({"model": clf, "features": feats, "classes": classes}, f"{MODELS}/cat_precheck.joblib")

    same_note = (" The two are equal here: at the score where precision reaches 0.8, recall is already above 0.9,"
                 " so there is no Medium band on this data.") if medium == high else ""
    agg = {k: (np.mean([r[k] for r in runs]), np.std([r[k] for r in runs])) for k in runs[0]}
    fmt = lambda k: f"{agg[k][0]:.3f} ± {agg[k][1]:.3f}"  # noqa: E731
    rep = f"""# Precheck model ({VERSION}) - used by POST /api/precheck

{split_label(df.timestamp)}. Trained on payments only ({int(tr.sum()):,} train / {int(va.sum()):,} validation /
{int(te.sum()):,} test rows, {y[te].mean():.1%} fraud in test). Mean ± std over seeds {seeds}.

**Features ({len(feats)})** - only what is known before paying, no SMS: {", ".join(f"`{f}`" for f in feats)}.
The history (b_) and graph (g_) features come from the live Redis feature store at check time
(`ml/features/live_features.py`); `ml/evaluation/feature_parity.py` shows they equal the offline values.

**Calibration and thresholds (validation days, seed {seeds[0]} model):** isotonic regression; Medium >= {medium:.3f}
(recall still >= 0.9), High >= {high:.3f} (precision reaches 0.8).{same_note}

## Test metrics (calibrated scores)
| PR-AUC | ROC-AUC | Precision at High | Recall at High | F1 at High | Recall at Medium | Share of checks >= Medium |
|---|---|---|---|---|---|---|
| {fmt('PR_AUC')} | {fmt('ROC_AUC')} | {fmt('Precision_High')} | {fmt('Recall_High')} | {fmt('F1_High')} | {fmt('Recall_Medium')} | {fmt('Alert_rate_Medium')} |

For comparison, the full A+B+C model (it also uses the SMS, so it can only run after the SMS arrives) reaches
PR-AUC {full_ap:.3f} on the same test payments (seed {seeds[0]}). The gap is the price of checking before the SMS exists.

## Risk bands on the test payments (seed {seeds[0]}; rows = band, columns = is_fraud)
| band | legit | fraud |
|---|---|---|
""" + "\n".join(f"| {b} | {int(band_tab.loc[b].get(0, 0))} | {int(band_tab.loc[b].get(1, 0))} |" for b in band_tab.index) + f"""

Model + calibration time per check: {latency:.2f} ms (one row, float32 array, 1 thread).

## Fraud-type classifier (cat_precheck.joblib)
Trained on fraud payments from the train + validation days ({len(fr_tr):,} rows, {len(classes)} types: {", ".join(classes)});
macro-F1 on the {len(fr_te):,} test-period fraud payments: {cat_f1:.3f} (model alone, before rules and SHAP fallback).
"""
    open(f"{DOCS}/results_precheck.md", "w", encoding="utf-8").write(rep)
    print(rep)


if __name__ == "__main__":
    main()
