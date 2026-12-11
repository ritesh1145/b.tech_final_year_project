"""
parser_eval.py - how accurate is the SMS parser, and does the live text model see what it was trained on?

  1. Hand-checked sets: tuning + holdout, and a 30-SMS blind set of new formats (sms_parser_blind.csv); 50 SMS in real-world formats (bank, app, wallet, biller, scam, Hindi / Hinglish)
     labelled by hand in data/eval/sms_parser_gold.csv. Accuracy per field + every error listed.
  2. Dataset agreement: parse_sms() on all 15,000 generated SMS vs the generator's own columns.
  3. Train/serve parity: the 10 text-model features built live from the parsed SMS
     (ml_service.text_features) vs the same features in data/processed/features.csv used for training,
     and how much the text model's score and risk band move because of the differences.

Label rules for the hand-checked set:
  amount        the first money amount in the SMS (blank = none)
  vpa           the payee / payer UPI id (blank = none; e-mail addresses are not UPI ids)
  txn_type      debit (money left your account), credit (money came in), request (a collect / mandate
                request waiting for approval), alert (asks you to act: KYC, lottery, call, return money),
                unknown (informational: OTP, bill due, recharge done, failed payment)
  link_or_phone 1 if the SMS has a link or a mobile number to contact. Bank toll-free numbers (1800...)
                and mobile numbers that are part of a UPI id do not count (same rule as the generator).
  urgent        1 if it threatens a block / suspension / deadline within about a day

Run from the repo root:  python ml/evaluation/parser_eval.py     -> docs/results_parser.md
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from services.sms_parser import parse_sms  # noqa: E402
from services.ml_service import SERVICE, band  # noqa: E402

TEXT_FEATURES = SERVICE.text["features"]


def same_amount(pred, gold, tol=0.01):
    if pd.isna(gold):
        return pred is None
    return pred is not None and abs(pred - gold) <= tol


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def prf(y, p):
    tp, fp, fn = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum()), int(((y == 1) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return prec, rec, fp, fn


# ---------------- 1. hand-checked sets, parser v1 vs now (v3) ----------------
FIELDS = ["amount", "vpa", "txn_type", "link_or_phone", "urgent"]


def check(parse, gold):
    rows, errors = [], []
    for g in gold.itertuples():
        p = parse(g.sms_text)
        gv = None if pd.isna(g.vpa) else g.vpa.lower()
        want = {"amount": g.amount, "vpa": gv, "txn_type": g.txn_type, "link_or_phone": g.link_or_phone, "urgent": g.urgent}
        got = {"amount": p.amount, "vpa": p.vpa, "txn_type": p.txn_type, "link_or_phone": p.contains_url_or_phone,
               "urgent": int(p.urgency_score >= 3)}
        ok = {"amount": same_amount(p.amount, g.amount), **{f: got[f] == want[f] for f in FIELDS[1:]}}
        rows.append({"style": g.style, **ok, "pred_lp": got["link_or_phone"], "pred_urgent": got["urgent"]})
        for f in FIELDS:
            if not ok[f]:
                w = "none" if (want[f] is None or (isinstance(want[f], float) and np.isnan(want[f]))) else want[f]
                shown = f"{got[f]} (score {p.urgency_score})" if f == "urgent" else got[f]
                errors.append({"id": g.id, "field": f, "expected": w, "parsed": "none" if shown is None else shown,
                               "sms": g.sms_text[:70].replace("|", "/")})
    res = pd.DataFrame(rows)
    out = {f: res[f].mean() for f in FIELDS}
    out["all five fields"] = res[FIELDS].all(axis=1).mean()
    lp, ur = prf(gold.link_or_phone, res.pred_lp), prf(gold.urgent, res.pred_urgent)
    out.update({"link/phone precision": lp[0], "link/phone recall": lp[1],
                "urgent precision": ur[0], "urgent recall": ur[1]})
    return out, pd.DataFrame(errors), res


v1 = importlib.import_module("sms_parser_v1").parse_sms
tune = pd.read_csv(ROOT / "data" / "eval" / "sms_parser_gold.csv", dtype={"vpa": str})
hold = pd.read_csv(ROOT / "data" / "eval" / "sms_parser_holdout.csv", dtype={"vpa": str})
runs = {"tuning v1": check(v1, tune), "tuning v3": check(parse_sms, tune),
        "holdout v1": check(v1, hold), "holdout v3": check(parse_sms, hold)}
acc = pd.DataFrame({"metric": list(runs["tuning v1"][0])} |
                   {k: [f"{v:.2f}" for v in r[0].values()] for k, r in runs.items()})
blind = pd.read_csv(ROOT / "data" / "eval" / "sms_parser_blind.csv", dtype={"vpa": str})
v2 = importlib.import_module("sms_parser_v2").parse_sms        # frozen parser before the 10 Dec 2026 fixes
blind_acc_v2, blind_err_v2, _ = check(v2, blind)
blind_acc, blind_err, blind_res = check(parse_sms, blind)
blind_tab = md(pd.DataFrame({"metric": list(blind_acc),
                             "v2 (blind, before the fixes)": [f"{v:.2f}" for v in blind_acc_v2.values()],
                             "v3 (after; no longer blind)": [f"{v:.2f}" for v in blind_acc.values()]}))

# v3 must not change any field on the generated data (so every model sees what it was trained on)
same_rows = []
for name in ("upi_v2", "upi_v3", "upi_v3_stream"):
    f = ROOT / "data" / "raw" / f"{name}.csv"
    if not f.exists():
        continue
    texts = pd.read_csv(f, usecols=["sms_text"]).sms_text.fillna("")
    a, b = [v2(t) for t in texts], [parse_sms(t) for t in texts]
    row = {"dataset": f"`{name}.csv`", "SMS": f"{len(texts):,}"}
    for k in ("amount", "vpa", "txn_type", "contains_url_or_phone", "urgency_score"):
        row[k] = int(sum(getattr(x, k) != getattr(y, k) for x, y in zip(a, b)))
    same_rows.append(row)
same_tab = md(pd.DataFrame(same_rows))
blind_style = blind_res.groupby("style").apply(
    lambda d: pd.Series({"n": len(d), **{f: f"{d[f].mean():.2f}" for f in FIELDS},
                         "all five": f"{d[FIELDS].all(axis=1).mean():.2f}"}), include_groups=False).reset_index()
# second blind set, written by Ritesh (11 Dec 2026) without looking at the parser; v3 was NOT changed after it
blind2 = pd.read_csv(ROOT / "data" / "eval" / "sms_parser_blind2.csv", dtype={"vpa": str})
b2_acc_v2, _, _ = check(v2, blind2)
b2_acc, b2_err, b2_res = check(parse_sms, blind2)
b2_tab = md(pd.DataFrame({"metric": list(b2_acc), "v2": [f"{v:.2f}" for v in b2_acc_v2.values()],
                          "**v3 (blind)**": [f"**{v:.2f}**" for v in b2_acc.values()]}))
b2_style = b2_res.groupby("style").apply(
    lambda d: pd.Series({"n": len(d), **{f: f"{d[f].mean():.2f}" for f in FIELDS},
                         "all five": f"{d[FIELDS].all(axis=1).mean():.2f}"}), include_groups=False).reset_index()
res_h = runs["holdout v3"][2]
by_style = res_h.groupby("style").apply(lambda d: pd.Series({"n": len(d), "all fields correct (v3)": f"{d[FIELDS].all(axis=1).mean():.2f}"}),
                                        include_groups=False).reset_index()

# ---------------- 2. dataset agreement ----------------
raw = pd.read_csv(ROOT / "data" / "raw" / "upi_v2.csv")
parsed = [parse_sms(t) for t in raw.sms_text]
p_amt = np.array([np.nan if p.amount is None else p.amount for p in parsed])
p_vpa = pd.Series([p.vpa for p in parsed])
in_sms = raw.apply(lambda r: isinstance(r.receiver_vpa, str) and r.receiver_vpa.lower() in r.sms_text.lower(), axis=1)
has_amt = raw.amount > 0
ds = pd.DataFrame([
    ("amount within Rs 1 (rows with amount > 0)", int(has_amt.sum()),
     np.mean(np.abs(p_amt[has_amt] - raw.amount[has_amt]) <= 1.0)),
    ("no amount found (rows with amount = 0)", int((~has_amt).sum()), np.mean(np.isnan(p_amt[~has_amt]))),
    ("payee UPI id exact (rows whose SMS shows it)", int(in_sms.sum()),
     np.mean(p_vpa[in_sms].values == raw.receiver_vpa[in_sms].str.lower().values)),
    ("contains_url_or_phone", len(raw), np.mean([p.contains_url_or_phone for p in parsed] == raw.contains_url_or_phone)),
    ("urgency_score (1-5) exact", len(raw), np.mean([p.urgency_score for p in parsed] == raw.urgency_score)),
], columns=["check", "rows", "agreement"])
ds["agreement"] = ds.agreement.map(lambda v: f"{v:.3f}")
old = [v1(t) for t in raw.sms_text]
same_out = np.mean([a == b for a, b in zip(old, parsed)])
model_fields = ["amount", "vpa", "contains_url_or_phone", "urgency_score"]          # what the text model uses
same_model = np.mean([all(getattr(a, f) == getattr(b, f) for f in model_fields) for a, b in zip(old, parsed)])
diff_type = pd.Series([f"{s}: {a.txn_type} -> {b.txn_type}" for a, b, s in zip(old, parsed, raw.fraud_scenario)
                       if a.txn_type != b.txn_type]).value_counts()
vpa_hidden = int((raw.receiver_vpa.notna() & ~in_sms).sum())
hidden_by = raw[raw.receiver_vpa.notna() & ~in_sms].fraud_scenario.value_counts()

# ---------------- 3. train / serve parity of the text-model features ----------------
feat = pd.read_csv(ROOT / "data" / "processed" / "features.csv").set_index("txn_id")
raw = raw.set_index("txn_id")
live = pd.concat([SERVICE.text_features(raw.at[t, "sms_text"], p) for t, p in zip(raw.index, parsed)])
live.index = raw.index
off = feat.loc[raw.index, TEXT_FEATURES]
par = []
for f in TEXT_FEATURES:
    d = (live[f] - off[f]).abs()
    tol = 1.0 if f == "a_amount" else 0.01 if f == "a_log_amount" else 1e-9
    par.append({"feature": f, "rows that differ": int((d > tol).sum()), "match": f"{(d <= tol).mean():.3f}"})
par = pd.DataFrame(par)
m, thr = SERVICE.text["model"], SERVICE.text["threshold"]
p_live, p_off = m.predict_proba(live)[:, 1], m.predict_proba(off)[:, 1]
b_live = np.array([band(p, thr) for p in p_live])
b_off = np.array([band(p, thr) for p in p_off])
moved = pd.Series(b_off != b_live)
flips = pd.crosstab(pd.Series(b_off, name="trained-on features"), pd.Series(b_live, name="live parser features"))
y = feat.loc[raw.index, "is_fraud"].values
from sklearn.metrics import average_precision_score  # noqa: E402
day = (pd.to_datetime(feat.loc[raw.index, "timestamp"]) - pd.to_datetime(feat.timestamp).min()).dt.days.values
te = day >= 75
pr_off, pr_live = average_precision_score(y[te], p_off[te]), average_precision_score(y[te], p_live[te])

# ---------------- report ----------------
rep = f"""# SMS parser accuracy and train/serve parity

Script: `ml/evaluation/parser_eval.py`. Parser: `backend/services/sms_parser.py` (regex).

## 1. Hand-checked SMS, parser v1 (before) vs v3 (now)
Two hand-labelled sets in formats the generator does not produce (other banks' wording, wallets, billers,
mandates, Hindi / Hinglish, scams), labelled with the rules at the top of the script:

- **Tuning set** (`data/eval/sms_parser_gold.csv`, {len(tune)} SMS): written first; the v1 errors on it were used to
  write the v2 fixes, so its v2 score is optimistic.
- **Holdout set** (`data/eval/sms_parser_holdout.csv`, {len(hold)} SMS): written after the fixes and not used to change
  the parser. Its author knew the v2 rules, so it is not fully blind; a set written by a teammate would be better.

{md(acc)}

Holdout v3 by style:

{md(by_style)}

Remaining v3 errors on the holdout set:

{md(runs["holdout v3"][1]) if len(runs["holdout v3"][1]) else "No errors."}

v1 errors on the tuning set (what the fixes were written from):

{md(runs["tuning v1"][1])}

## 1b. Blind set (new formats only)
`data/eval/sms_parser_blind.csv`, {len(blind)} SMS in formats that are in neither set above: amounts in lakh
(`Rs 2.5 lakh`, `Rs 1,25,000`), postpaid / utility / card bills, Hindi-English mixes (romanised and Devanagari) and
collect / AutoPay requests. Labelled with the same rules before the parser was run on them (Pareekshit).
Parser v2 was scored on it blind; **v3 (10 Dec 2026) was then written from those errors**, so the v3 column is a
tuning score, not a blind one. A new blind set written by someone else is needed for an honest v3 number.

{blind_tab}

Parser v3 vs v2 on every generated SMS - number of rows where a field changed (must be 0 for the fields the text
model uses: amount, vpa, contains_url_or_phone, urgency_score):

{same_tab}

v2 errors on the blind set before the fixes ({len(blind_err_v2)} field errors):

{md(blind_err_v2) if len(blind_err_v2) else "No errors."}

v3 by style:

{md(blind_style)}

Remaining v3 errors on the blind set ({len(blind_err)} field errors):

{md(blind_err) if len(blind_err) else "No errors."}

## 1c. Second blind set (the honest v3 number)
`data/eval/sms_parser_blind2.csv`, {len(blind2)} SMS written by Ritesh on 11 Dec 2026 without looking at the parser:
other banks and wallets, UPI AutoPay / mandates, refunds, new urgency wording, Devanagari Hindi, Hinglish and scams,
labelled with the rules at the top of this script. **Parser v3 was not changed after seeing it**, so the v3 column is
a blind score.

{b2_tab}

v3 by style:

{md(b2_style)}

v3 errors on the second blind set ({len(b2_err)} field errors; left unfixed so the score stays blind):

{md(b2_err) if len(b2_err) else "No errors."}

## 2. Agreement with the generator on all {len(raw):,} dataset SMS
{md(ds)}

v1 and the current parser (v3) give identical amount, UPI id, link/phone and urgency (the fields the text model uses) on
**{same_model:.4f}** of the dataset SMS, so the fixes do not change what the models were trained on. All five
fields are identical on {same_out:.4f}; the only changes are `txn_type`
({", ".join(f"{k} ({v})" for k, v in diff_type.items()) or "none"}).

{vpa_hidden} rows have a payee in the data that does **not** appear in the SMS text
({", ".join(f"{k}: {v}" for k, v in hidden_by.items())}).

## 3. Train/serve parity of the text model's 10 features
Live = what `/api/analyze-sms` builds from the parsed SMS. Trained-on = `features.csv`, built from the
generator's columns. Same 15,000 SMS.

{md(par)}

Text-model score: mean |difference| {np.mean(np.abs(p_live - p_off)):.4f}, max {np.max(np.abs(p_live - p_off)):.3f}.
Risk band changes on **{moved.sum()} of {len(moved):,} SMS ({moved.mean():.2%})**.
Test-period PR-AUC of the text model: {pr_off:.3f} on trained-on features, {pr_live:.3f} on live parser features.

{md(flips.reset_index().rename(columns={"trained-on features": "trained-on band"}))}
"""
(ROOT / "docs" / "results_parser.md").write_text(rep, encoding="utf-8")
print(rep)
