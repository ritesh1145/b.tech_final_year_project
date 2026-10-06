"""
train_text_model.py - XGBoost trained ONLY on what a pasted SMS contains.

Why: a pasted SMS has no user history and no graph context, so the full A+B+C model
cannot honestly score it. This model uses 10 content features, no sender header, no app,
no clock time. It doubles as the 'without sender_header' robustness experiment.

Run:  python ml/train_text_model.py        -> ml/models/xgb_text.joblib
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score
from xgboost import XGBClassifier

TEXT_FEATURES = ["a_amount", "a_log_amount", "a_sms_len", "a_contains_url_or_phone", "a_urgency",
                 "a_has_pin_word", "a_has_request_word", "a_has_refund_word",
                 "a_vpa_missing", "a_vpa_scam_word"]

df = pd.read_csv("data/processed/features.csv", parse_dates=["timestamp"])
day = (df.timestamp - df.timestamp.min()).dt.days
tr, va, te = df[day < 60], df[(day >= 60) & (day < 75)], df[day >= 75]

spw = (tr.is_fraud == 0).sum() / (tr.is_fraud == 1).sum()
m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                  scale_pos_weight=spw, eval_metric="aucpr", random_state=42, n_jobs=-1)
m.fit(tr[TEXT_FEATURES], tr.is_fraud)

pv = m.predict_proba(va[TEXT_FEATURES])[:, 1]
pr, rc, th = precision_recall_curve(va.is_fraud, pv)
thr = float(th[int(np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)))])

pt = m.predict_proba(te[TEXT_FEATURES])[:, 1]
yhat = (pt >= thr).astype(int)
print(f"Text-only model | test PR-AUC {average_precision_score(te.is_fraud, pt):.3f} | "
      f"precision {precision_score(te.is_fraud, yhat):.3f} recall {recall_score(te.is_fraud, yhat):.3f} "
      f"F1 {f1_score(te.is_fraud, yhat):.3f} | threshold {thr:.3f}")
te = te.assign(p=pt, pred=yhat)
print(te[te.is_fraud == 1].groupby("fraud_scenario").pred.mean().round(3).to_string())
joblib.dump({"model": m, "features": TEXT_FEATURES, "threshold": thr}, "ml/models/xgb_text.joblib")
print("saved ml/models/xgb_text.joblib")
