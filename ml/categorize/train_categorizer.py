"""
train_categorizer.py - trains the fraud-type classifiers and runs Experiment I
(rules only vs model only vs combined, macro-F1 on test-period fraud rows).

Two classifiers, matching the two API modes:
  cat_text.joblib - the 10 text features of xgb_text.joblib (pasted SMS)
  cat_full.joblib - the 36 A+B+C features of xgb_abc.joblib (replayed transaction)
Trained on FRAUD rows only, label = fraud_type (the v3 column, or taxonomy.py for v2), same time split
as the risk models (train + validation days -> test days).

Run from the repo root:  python ml/categorize/train_categorizer.py
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import confusion_matrix, f1_score
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import path, split_masks, split_ranges  # noqa: E402
from categorizer import categorize  # noqa: E402
from rules import apply_rules  # noqa: E402
from taxonomy import NAMES, fraud_type  # noqa: E402

MODELS, DOCS = path("out", "models"), path("out", "docs")
raw = pd.read_csv(path("data", "raw"))
feat = pd.read_csv(path("data", "features"), parse_dates=["timestamp"])
HAS_TYPE = "fraud_type" in raw                                 # v3 stores the true type per row
df = feat.merge(raw[["txn_id", "sms_text", "sender_header", "contains_url_or_phone"]
                    + (["fraud_type"] if HAS_TYPE else [])], on="txn_id")
if not HAS_TYPE:
    df["fraud_type"] = [fraud_type(s, t) for s, t in zip(df.fraud_scenario, df.sms_text)]
_, _, TE = split_masks(df.timestamp)
D_TR, D_VA, D_TE = split_ranges(df.timestamp)
fr = df[(df.is_fraud == 1) & (df.fraud_type != "none")]        # v3: label-noise rows have no type
tr, te = fr[~TE[fr.index]], fr[TE[fr.index]]                   # train + validation days | test days
CLASSES = sorted(fr.fraud_type.unique())
enc = {c: i for i, c in enumerate(CLASSES)}

risk = {"text": joblib.load(f"{MODELS}/xgb_text.joblib"), "full": joblib.load(f"{MODELS}/xgb_abc.joblib")}


def md(t):
    s = ["| " + " | ".join(str(c) for c in t.columns) + " |", "|" + "---|" * len(t.columns)]
    return "\n".join(s + ["| " + " | ".join(str(x) for x in r) + " |" for r in t.values])


sections = []
for mode in ["text", "full"]:
    feats = risk[mode]["features"]
    clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.8,
                        colsample_bytree=0.8, objective="multi:softprob", random_state=42, n_jobs=-1)
    w = tr.fraud_type.map(len(tr) / (len(CLASSES) * tr.fraud_type.value_counts()))   # balance classes
    clf.fit(tr[feats], tr.fraud_type.map(enc), sample_weight=w)
    joblib.dump({"model": clf, "features": feats, "classes": CLASSES}, f"{MODELS}/cat_{mode}.joblib")

    P = clf.predict_proba(te[feats])
    sv = shap.TreeExplainer(risk[mode]["model"]).shap_values(te[feats])
    recent = te.g_user_txn_count_10min if mode == "full" else pd.Series([None] * len(te), index=te.index)
    y = te.fraud_type.values
    rules_only, model_only, combined, sources = [], [], [], []
    for i, r in enumerate(te.itertuples()):
        rr = apply_rules(r.sms_text, r.contains_url_or_phone, r.sender_header, recent.iloc[i])[0]
        rules_only.append(rr or "unknown")
        model_only.append(CLASSES[int(np.argmax(P[i]))])
        c = categorize(r.sms_text, r.contains_url_or_phone, r.sender_header, recent.iloc[i],
                       dict(zip(CLASSES, P[i])), list(zip(feats, sv[i])))
        combined.append(c["primary"]); sources.append(c["source"])

    def score(pred):
        return f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0)

    covered = np.mean([p != "unknown" for p in rules_only])
    t = pd.DataFrame([
        {"Method": "Rules only", "Macro_F1": round(score(rules_only), 3), "Accuracy": round(np.mean(np.array(rules_only) == y), 3),
         "Note": f"rules fire on {covered:.0%} of fraud rows"},
        {"Method": "Model only", "Macro_F1": round(score(model_only), 3), "Accuracy": round(np.mean(np.array(model_only) == y), 3), "Note": ""},
        {"Method": "Combined (rules > model > SHAP)", "Macro_F1": round(score(combined), 3),
         "Accuracy": round(np.mean(np.array(combined) == y), 3),
         "Note": ", ".join(f"{k} {v}" for k, v in pd.Series(sources).value_counts().items())},
    ])
    cm = pd.DataFrame(confusion_matrix(y, combined, labels=CLASSES), index=CLASSES, columns=CLASSES)
    cm.insert(0, "true \\ predicted", CLASSES)
    per = pd.DataFrame({"fraud_type": CLASSES, "name": [NAMES[c] for c in CLASSES],
                        "n_test": [int((y == c).sum()) for c in CLASSES],
                        "F1_combined": f1_score(y, combined, labels=CLASSES, average=None, zero_division=0).round(3)})
    label = (f"Text-only (pasted SMS, {len(feats)} features)" if mode == "text"
             else f"Full context (A+B+C, {len(feats)} features)")
    sections.append(f"## {label}\n{md(t)}\n\nPer type:\n{md(per)}\n\nConfusion matrix (combined):\n{md(cm)}\n")
    print(label); print(t.to_string(index=False)); print()

LABEL_SOURCE = ("Labels are the generator's `fraud_type` column (dataset v3, C1-C9); label-noise rows "
                "(is_fraud flipped, fraud_type none) are left out." if HAS_TYPE else
                "Labels come from `ml/categorize/taxonomy.py` (our 6 scenarios mapped to C-types).")
rep = f"""# Experiment I - can the system name the fraud type?

Test set: {len(te)} fraud rows from days {D_TE} (classifiers trained on fraud rows from days 0-{int(D_VA.split("-")[1])}).
{LABEL_SOURCE}
Rules only: a row where no rule fires counts as wrong. Combined: rules win, then the classifier
if its top probability >= 0.5, otherwise the SHAP fallback (graph -> C8, amount -> C9).

Caveat: C1 is defined by collect-request wording, which is also the C1 rule, so the C1 rule is
precise by construction. Real data would need human-labelled categories.

{chr(10).join(sections)}"""
open(f"{DOCS}/results_categorizer.md", "w", encoding="utf-8").write(rep)
print(f"saved {MODELS}/cat_text.joblib, {MODELS}/cat_full.joblib, {DOCS}/results_categorizer.md")
