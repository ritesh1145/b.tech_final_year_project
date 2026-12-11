"""
train_sms_model.py - SMS checker v2: XGBoost on message-level labels ("is this text a scam?").

Training data
  1. data/eval/sms_corpus.csv, train templates only (ml/sms/generate_sms_corpus.py): realistic bank / app / biller
     formats and scam families; 20% of these rows (stratified) are the validation set for the threshold
  2. v3 dataset SMS, train and validation days, with MESSAGE labels: a row is a scam message only if the
     transaction is fraud AND its SMS is a request or an alert, or it is a fake payment proof from a phone number.
     Fraud transactions whose SMS is an ordinary debit alert (mule, burst, stealth ...) are label 0 here: their text
     carries no evidence, only the history and the graph do (that is the full-context model's job).

Test sets (never used for training or the threshold)
  A. corpus test templates  (wording the model never saw)
  B. v3 test days, message labels
  C. seed_2500 (another generator): scam message = collect-request scam or phishing scenario
  D. 10 hand-written SMS (data/eval/sms_handwritten.csv)

The old text model (xgb_text.joblib, v1 features) is scored on the same sets with the same banding, and the safe-
message rule (sms_features.safe_reason) is reported separately.

Run:  $env:UPI_CONFIG="config_v3.yaml"; python ml/sms/train_sms_model.py
      -> <out.models>/xgb_sms_v2.joblib, docs/results_sms_v2.md
"""
import math
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("UPI_CONFIG", "config_v3.yaml")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "ml" / "sms"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

import sms_features as F  # noqa: E402
from config import path, split_masks  # noqa: E402

P = F.P                                           # the API's SMS parser
MODELS = Path(path("out", "models"))
OUT_MD = ROOT / "docs" / "results_sms_v2.md"
SEEDS = [42, 43, 44, 45, 46]


def band_of(p, thr):
    low = min(0.2, thr / 2)                       # same rule as backend ml_service.band
    return np.where(p >= thr, "High", np.where(p >= low, "Medium", "Low"))


# ---------- data ----------
corpus = pd.read_csv(ROOT / "data" / "eval" / "sms_corpus.csv").fillna({"sender_header": ""})
v3 = pd.read_csv(path("data", "raw"), parse_dates=["timestamp"])
v3["sender_header"] = v3.sender_header.fillna("").astype(str)
phone_sender = v3.sender_header.str.fullmatch(r"\+?\d[\d\s-]{6,}")
v3["label"] = ((v3.is_fraud == 1) & (v3.txn_type.isin(["collect", "alert"])
                                     | ((v3.fraud_scenario == "Fake Payment Proof") & phone_sender))).astype(int)
TR, VA, TE = split_masks(v3.timestamp)
seed = pd.read_csv(ROOT / "data" / "eval" / "seed_2500.csv").fillna({"sender_header": ""})
seed["label"] = seed.fraud_scenario.isin(["Reverse-Payment/Collect Scam", "Phishing/Account Block Scam"]).astype(int)
hand = pd.read_csv(ROOT / "data" / "eval" / "sms_handwritten.csv").fillna({"sender_header": ""})


def feats(df):
    return pd.DataFrame([F.features(t, s) for t, s in zip(df.sms_text, df.sender_header)])[F.FEATURES]


def v1_feats(df, cols):
    """The old text features, exactly as backend ml_service.text_features (v1) computed them."""
    rows = []
    for t in df.sms_text:
        pr = P.parse_sms(t)
        low, amt, vpa = t.lower(), pr.amount or 0.0, (pr.vpa or "").lower()
        rows.append({"a_amount": amt, "a_log_amount": math.log1p(amt), "a_sms_len": len(t),
                     "a_contains_url_or_phone": pr.contains_url_or_phone, "a_urgency": pr.urgency_score,
                     "a_has_pin_word": int("pin" in low),
                     "a_has_request_word": int(bool(re.search("request|approve|collect", low))),
                     "a_has_refund_word": int(bool(re.search("refund|cashback|reward|prize", low))),
                     "a_vpa_missing": int(pr.vpa is None),
                     "a_vpa_scam_word": int(any(w in vpa for w in ["refund", "winprize", "secure", "kyc", "cashback",
                                                                    "lottery", "verify", "support", "helpdesk", "reward"]))})
    return pd.DataFrame(rows)[cols].to_numpy(dtype=np.float32)


c_tr = corpus[corpus.split == "train"]
c_fit, c_val = train_test_split(c_tr, test_size=0.2, stratify=c_tr.label, random_state=42)
train = pd.concat([c_fit.assign(src="corpus"), v3[TR].assign(src="v3")], ignore_index=True)
val = pd.concat([c_val.assign(src="corpus"), v3[VA].assign(src="v3")], ignore_index=True)
tests = {"A. corpus, unseen templates": corpus[corpus.split == "test"], "B. v3 test days": v3[TE],
         "C. seed_2500": seed, "D. hand-written": hand}

Xtr, Xva = feats(train), feats(val)
Xte = {k: feats(d) for k, d in tests.items()}
w = np.where(train.src == "v3", 0.5, 1.0)         # v3 has 25k mostly identical alerts: the corpus counts more per row

# ---------- train over 5 seeds ----------
runs = []
for s in SEEDS:
    m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                      min_child_weight=2, eval_metric="aucpr", random_state=s, n_jobs=-1)
    m.fit(Xtr, train.label, sample_weight=w)
    pv = m.predict_proba(Xva)[:, 1]
    pr, rc, th = precision_recall_curve(val.label, pv)
    thr = float(th[int(np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)))])
    runs.append((s, m, thr))


def metrics(y, p, thr, safe=None):
    b = band_of(p, thr)
    if safe is not None:
        b = np.where(safe & (b != "Low"), "Low", b)
    y = np.asarray(y)
    flag = b != "Low"
    return {"PR-AUC": average_precision_score(y, p) if y.sum() else float("nan"),
            "scam recall (Medium+)": flag[y == 1].mean() if (y == 1).any() else float("nan"),
            "scam recall (High)": (b == "High")[y == 1].mean() if (y == 1).any() else float("nan"),
            "safe SMS flagged (Medium+)": flag[y == 0].mean(),
            "safe SMS flagged (High)": (b == "High")[y == 0].mean()}


rows = []
old = joblib.load(MODELS / "xgb_text.joblib")
for name, d in tests.items():
    y = d.label.values
    po = old["model"].predict_proba(v1_feats(d, old["features"]))[:, 1]
    rows.append({"set": name, "model": "old text model (v1)", **metrics(y, po, old["threshold"])})
    safe = np.array([F.safe_reason(r) is not None for r in Xte[name].to_dict("records")])
    for tag, sm in (("SMS checker v2", None), ("v2 + safe-message rule", safe)):
        ms = [metrics(y, m.predict_proba(Xte[name])[:, 1], thr, sm) for _, m, thr in runs]
        rows.append({"set": name, "model": tag, **{k: np.nanmean([x[k] for x in ms]) for k in ms[0]},
                     **{k + " sd": np.nanstd([x[k] for x in ms]) for k in ("PR-AUC",)}})
res = pd.DataFrame(rows)

# per-family view on the unseen templates (seed 42 model, with the rule)
s0, m0, t0 = runs[0]
A = tests["A. corpus, unseen templates"].copy()
A["p"] = m0.predict_proba(Xte["A. corpus, unseen templates"])[:, 1]
A["band"] = band_of(A.p.values, t0)
A.loc[[F.safe_reason(r) is not None for r in Xte["A. corpus, unseen templates"].to_dict("records")], "band"] = "Low"
fam = A.groupby(["label", "family"]).apply(lambda g: pd.Series({"rows": len(g), "flagged Medium+": (g.band != "Low").mean()}),
                                           include_groups=False).reset_index()
H = hand.copy()
H["old"] = old["model"].predict_proba(v1_feats(hand, old["features"]))[:, 1]
H["old_band"] = band_of(H.old.values, old["threshold"])
H["new"] = m0.predict_proba(Xte["D. hand-written"])[:, 1]
H["new_band"] = band_of(H.new.values, t0)
H.loc[[F.safe_reason(r) is not None for r in Xte["D. hand-written"].to_dict("records")], "new_band"] = "Low"

# ---------- save (seed 42 model is deployed) ----------
joblib.dump({"model": m0, "features": F.FEATURES, "threshold": t0, "version": "xgb-sms-v2",
             "trained_on": "sms_corpus train templates + v3 train days (message labels)"}, MODELS / "xgb_sms_v2.joblib")
imp = pd.Series(m0.feature_importances_, index=F.FEATURES).sort_values(ascending=False).head(10)


def table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


show = res[["set", "model", "PR-AUC", "scam recall (Medium+)", "scam recall (High)", "safe SMS flagged (Medium+)",
            "safe SMS flagged (High)"]]
md = f"""# SMS checker v2: message-level scam detection (`ml/sms/`)

Run: `$env:UPI_CONFIG="config_v3.yaml"; venv312\\Scripts\\python.exe ml/sms/train_sms_model.py` (this file is written by it).

## Why
The old text model (`xgb_text.joblib`) was trained on v3 **transaction** labels. Most v3 fraud SMS are ordinary bank
debit alerts (mule, burst, stealth payments), so it learned "large amount = fraud", and since every safe v3 SMS
carried an amount, "no amount = phishing". Real OTP messages and large credits were flagged.
The SMS checker v2 answers a different question: **is the message itself a scam?**
Transaction fraud that looks like a normal alert is left to the full-context and pre-payment models.

## Data
- Training: {len(c_fit):,} corpus SMS (train templates, `data/eval/sms_corpus.csv`) + {int(TR.sum()):,} v3 SMS (train days,
  message labels: fraud AND request / alert text, or fake payment proof from a phone number). Validation (threshold):
  {len(c_val):,} corpus + {int(VA.sum()):,} v3 SMS.
- Corpus: {len(corpus):,} SMS in {corpus.family.nunique()} families ({(corpus.label == 0).sum():,} safe, {(corpus.label == 1).sum():,} scam);
  every third template of a family is used only for test set A.
- Features: {len(F.FEATURES)} (`ml/sms/sms_features.py`); message length, raw amount and "no payee" were removed.
- 5 seeds ({SEEDS[0]}-{SEEDS[-1]}); mean shown (PR-AUC sd in the csv); bands as in the API (High >= threshold,
  Medium >= min(0.2, threshold/2)). Seed-42 threshold {t0:.3f}. Old model threshold {old['threshold']:.3f}.

## Results (message labels)
{table(show)}

Set sizes: A {len(tests['A. corpus, unseen templates']):,} ({int(tests['A. corpus, unseen templates'].label.sum())} scam),
B {len(tests['B. v3 test days']):,} ({int(tests['B. v3 test days'].label.sum())} scam),
C {len(seed):,} ({int(seed.label.sum())} scam), D {len(hand)} ({int(hand.label.sum())} scam).

## Unseen templates by family (seed 42, with the safe-message rule)
{table(fam)}

## Hand-written check (seed 42 model)
{table(H[['label', 'sms_text', 'old_band', 'new_band']].assign(sms_text=H.sms_text.str.slice(0, 70)))}

## Most important features (seed 42, gain share)
{table(imp.rename('importance').reset_index().rename(columns={'index': 'feature'}))}

## Limits
All sets except D are generated; D has only {len(hand)} messages, written by us while the features were designed, so
D is a sanity check, not a blind test. On the unseen templates two families stay weak (table above): credit-card
statement / postpaid bill reminders are often flagged, and "accept the request to get money" scams without the word
PIN are often missed. They were left as they are so that set A stays an honest held-out test. The safe-message rule
changed no result on these sets (the model already scored those messages Low); it stays as a guard for formats the
corpus does not cover. The old model's numbers here use message labels, so they differ from
`docs/v3/results_seed2500.md`, which used transaction labels. The corpus follows public formats of
bank, UPI-app and scam SMS, but a set of real, labelled SMS from phones is still needed before any claim about real
messages. Set B's scam messages come from the same v3 templates as its training days, so B is the easiest set.
"""
OUT_MD.write_text(md, encoding="utf-8")
res.to_csv(ROOT / "docs" / "results_sms_v2.csv", index=False)
print(show.round(3).to_string(index=False))
print(H[["label", "old_band", "new_band", "sms_text"]].assign(sms_text=H.sms_text.str.slice(0, 60)).to_string(index=False))
print("saved", MODELS / "xgb_sms_v2.joblib", "and", OUT_MD)
