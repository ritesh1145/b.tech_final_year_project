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
  - XGBoost settings from the config (xgb.precheck, tuned by ml/tune_xgb.py), same time split, all config seeds
  - isotonic calibration fitted on the validation days, so a score of 0.8 means ~80% of such checks are fraud
  - thresholds from validation by the shared rule in ml/risk.py (config risk:): High = precision reaches 0.8,
    Medium = recall still >= 0.9, capped so at most 10% of validation payments are Medium or higher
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
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "categorize"))
from config import load_config, path, risk_rule, split_label, split_masks, xgb_params  # noqa: E402
from risk import thresholds  # noqa: E402
from taxonomy import fraud_type  # noqa: E402

VERSION = "xgb-precheck-v2"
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
    return XGBClassifier(**xgb_params("precheck"), scale_pos_weight=spw, eval_metric="aucpr", n_jobs=-1,
                         random_state=seed)


def metrics(y, p, t):
    yh, ym, yg = (p >= t["high"]).astype(int), (p >= t["medium"]).astype(int), (p >= t["medium_by_recall"]).astype(int)
    return dict(PR_AUC=average_precision_score(y, p), ROC_AUC=roc_auc_score(y, p),
                Precision_High=precision_score(y, yh, zero_division=0), Recall_High=recall_score(y, yh),
                F1_High=f1_score(y, yh), Recall_Medium=recall_score(y, ym),
                Precision_Medium=precision_score(y, ym, zero_division=0), Alert_rate_Medium=float(ym.mean()),
                Recall_Medium_guide=recall_score(y, yg), Alert_rate_Medium_guide=float(yg.mean()))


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
        t = thresholds(y[va], cal.predict(raw_va))
        p_te = cal.predict(m.predict_proba(df.loc[te, feats])[:, 1])
        runs.append(metrics(y[te], p_te, t))
        if keep is None:
            keep = (m, cal, t, p_te)

    # the full A+B+C model on the same payment rows, for comparison (needs the SMS, so it cannot run at precheck)
    full_feats = [c for c in df if c.startswith(("a_", "b_", "g_")) and not c.startswith("a_channel_")]
    full = XGBClassifier(**xgb_params("full"), scale_pos_weight=spw, eval_metric="aucpr", n_jobs=-1,
                         random_state=seeds[0]).fit(df.loc[tr, full_feats], y[tr])
    full_ap = average_precision_score(y[te], full.predict_proba(df.loc[te, full_feats])[:, 1])

    m, cal, t, p_te = keep
    medium, high = t["medium"], t["high"]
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
                 "thresholds": {"medium": medium, "high": high}, "threshold_rule": t,
                 "xgb_params": xgb_params("precheck"),
                 "test_metrics": {k: float(v) for k, v in runs[0].items()}}, f"{MODELS}/xgb_precheck.joblib")
    joblib.dump({"model": clf, "features": feats, "classes": classes}, f"{MODELS}/cat_precheck.joblib")

    agg = {k: (np.mean([r[k] for r in runs]), np.std([r[k] for r in runs])) for k in runs[0]}
    fmt = lambda k: f"{agg[k][0]:.3f} ± {agg[k][1]:.3f}"  # noqa: E731
    rule = risk_rule()
    same_note = (" Medium and High are equal here: at the score where precision reaches the target, recall is already"
                 " above the Medium target, so there is no separate Medium band on this data.") if medium == high else ""
    if t["medium_by_budget"] is not None and t["medium"] > t["medium_by_recall"]:
        cap_note = (f" The guide's recall rule alone would put Medium at {t['medium_by_recall']:.3f}, which flags"
                    f" {agg['Alert_rate_Medium_guide'][0]:.0%} of test payments (recall {agg['Recall_Medium_guide'][0]:.3f});"
                    f" the alert budget of {rule['alert_budget']:.0%} raises it to {medium:.3f}.")
    elif rule["alert_budget"] is not None:
        cap_note = " The alert budget does not bind on this data (the recall rule already flags few enough payments)."
    else:
        cap_note = ""
    cap_rule = (f", capped so at most {rule['alert_budget']:.0%} of validation payments are Medium or higher"
                if rule["alert_budget"] is not None else ", no alert budget")
    p = xgb_params("precheck")
    params = ", ".join(f"{k}={v}" for k, v in p.items())
    rep = f"""# Precheck model ({VERSION}) - used by POST /api/precheck

{split_label(df.timestamp)}. Trained on payments only ({int(tr.sum()):,} train / {int(va.sum()):,} validation /
{int(te.sum()):,} test rows, {y[te].mean():.1%} fraud in test). Mean ± std over seeds {seeds}.

**Features ({len(feats)})** - only what is known before paying, no SMS: {", ".join(f"`{f}`" for f in feats)}.
The history (b_) and graph (g_) features come from the live Redis feature store at check time
(`ml/features/live_features.py`); `ml/evaluation/feature_parity.py` shows they equal the offline values.

**XGBoost settings (config xgb.precheck):** {params}.

**Calibration and thresholds (validation days, seed {seeds[0]} model):** isotonic regression, then the rule in
`ml/risk.py`: High >= {high:.3f} (validation precision reaches {rule['high_precision']}); Medium >= {medium:.3f}
(validation recall still >= {rule['medium_recall']}{cap_rule}).{cap_note}{same_note}

## Test metrics (calibrated scores)
| PR-AUC | ROC-AUC | Precision at High | Recall at High | F1 at High | Precision at Medium | Recall at Medium | Share of checks >= Medium |
|---|---|---|---|---|---|---|---|
| {fmt('PR_AUC')} | {fmt('ROC_AUC')} | {fmt('Precision_High')} | {fmt('Recall_High')} | {fmt('F1_High')} | {fmt('Precision_Medium')} | {fmt('Recall_Medium')} | {fmt('Alert_rate_Medium')} |

With the guide's recall rule only (no alert budget): recall at Medium {fmt('Recall_Medium_guide')}, share of checks
>= Medium {fmt('Alert_rate_Medium_guide')}.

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
