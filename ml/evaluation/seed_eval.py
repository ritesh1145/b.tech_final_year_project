"""
seed_eval.py - extra test set: the old 2,500 seed records (different generator) sent through the real
POST /api/analyze-sms endpoint. Does the SMS-only model work on messages it was never trained on?

Every SMS in data/eval/seed_2500.csv (made by ml/convert_seed.py) is sent with its sender header, exactly as the
dashboard or the phone app would. Nothing is retrained or tuned on this data: the model, its threshold and the
fraud-type rules are the ones the API already uses, so this is an honest out-of-distribution check.

Reports: PR-AUC / ROC-AUC of the risk score, recall and precision at the API's bands, how often each old
scenario is flagged, fraud-type accuracy (C1 / C3 / C9 rows) and parser accuracy (amount and payee).

Run from the repo root:  python ml/evaluation/seed_eval.py       (v3 models: UPI_CONFIG=config_v3.yaml ...)
Out: <docs>/results_seed2500.md
"""
import os
os.environ.setdefault("AUTH", "off")   # experiments call the API without an account (services/auth.py)
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("UPI_CONFIG", "config.yaml")   # scripts default to v2; the backend alone defaults to v3
os.environ.setdefault("FEATURE_STORE_PRELOAD", "0")  # the SMS path does not use the live feature store
os.environ.setdefault("STORAGE", "memory")
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, os.path.join(ROOT, "ml"))
os.chdir(os.path.join(ROOT, "backend"))

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from config import path  # noqa: E402

DATA = os.path.join(ROOT, "data", "eval", "seed_2500.csv")


def main_():
    if not os.path.exists(DATA):
        sys.exit("data/eval/seed_2500.csv not found - run python ml/convert_seed.py first")
    d = pd.read_csv(DATA)
    client = TestClient(main.app)
    rows, t0 = [], time.time()
    for r in d.itertuples():
        res = client.post("/api/analyze-sms", json={"sms_text": r.sms_text, "sender_header": r.sender_header})
        res.raise_for_status()
        j = res.json()
        rows.append({"p": j["risk_score"], "band": j["risk_band"],
                     "category": (j.get("category") or {}).get("primary"),
                     "amount": j["parsed"]["amount"], "vpa": j["parsed"]["vpa"], "model": j["model_version"]})
    secs = time.time() - t0
    r = pd.concat([d, pd.DataFrame(rows).drop(columns=["amount", "vpa"])], axis=1)
    y = r.is_fraud
    flag_m, flag_h = r.band.isin(["Medium", "High"]).astype(int), (r.band == "High").astype(int)

    head = pd.DataFrame([{
        "PR-AUC": average_precision_score(y, r.p), "ROC-AUC": roc_auc_score(y, r.p),
        "Precision (High)": precision_score(y, flag_h, zero_division=0), "Recall (High)": recall_score(y, flag_h),
        "F1 (High)": f1_score(y, flag_h),
        "Precision (Medium+)": precision_score(y, flag_m, zero_division=0), "Recall (Medium+)": recall_score(y, flag_m),
        "False alarms on legit (Medium+)": flag_m[y == 0].mean()}])

    scen = (r.assign(medium_plus=flag_m, high=flag_h)
            .groupby("fraud_scenario").agg(rows=("is_fraud", "size"), is_fraud=("is_fraud", "max"),
                                           flagged_medium_plus=("medium_plus", "mean"), flagged_high=("high", "mean"),
                                           mean_score=("p", "mean"))
            .sort_values(["is_fraud", "flagged_medium_plus"], ascending=[False, False]).reset_index())

    typed = r[r.fraud_type.isin(["C1", "C3", "C9"]) & flag_m.astype(bool)]
    type_acc = (typed.category == typed.fraud_type).mean() if len(typed) else float("nan")
    per_type = pd.DataFrame([{"fraud_type": k, "flagged rows": len(g), "type correct": (g.category == k).mean(),
                              "most common answer": g.category.value_counts().index[0] if g.category.notna().any() else "-"}
                             for k, g in typed.groupby("fraud_type")])

    api = pd.DataFrame(rows)                           # parsed values, compared with the seed's own columns
    amt_ok = np.isclose(api.amount.fillna(-1).astype(float), d.amount.astype(float), rtol=0, atol=0.01)
    vpa_has = d.receiver_vpa.notna() & d.apply(lambda x: str(x.receiver_vpa) in x.sms_text, axis=1)
    vpa_ok = (api.vpa.str.lower() == d.receiver_vpa.str.lower())[vpa_has]

    f = lambda x: f"{x:.3f}"  # noqa: E731

    def md(df):
        cell = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
        lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
        lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
        return "\n".join(lines)
    rep = f"""# Extra test set: the 2,500 seed records through POST /api/analyze-sms

Data: `data/eval/seed_2500.csv` ({len(d):,} SMS, {y.mean():.1%} fraud), converted from the old v1 data by
`ml/convert_seed.py`. It was made by a different generator (other message templates, banks and amounts) and was
never used for training, tuning or thresholds. Model: `{r.model.iloc[0]}` from `{Path(os.path.relpath(path('out', 'models'), ROOT)).as_posix()}`
(config `{os.environ['UPI_CONFIG']}`), with the API's own bands. {len(d):,} requests in {secs:.0f} s.

## Risk score and bands
{md(head)}

## How often each old scenario is flagged
{md(scen)}

## Fraud type (fraud rows flagged Medium or higher, types C1 / C3 / C9 only)
Correct type: **{f(type_acc)}** of {len(typed):,} rows.

{md(per_type) if len(per_type) else "(none flagged)"}

## Parser on the seed messages
Amount read correctly: **{amt_ok.mean():.1%}** of {len(d):,} SMS. Payee VPA read correctly: **{vpa_ok.mean():.1%}**
of the {int(vpa_has.sum()):,} SMS that contain one.

## Reading
The seed messages are written differently from the v2/v3 training data, so this is the hardest test the SMS-only
model gets. Scenarios with a low flagged share show which message styles the training generator does not cover;
they are candidates for new templates (or for real labelled SMS) rather than for retuning on this set.
"""
    out = f"{path('out', 'docs')}/results_seed2500.md"
    open(out, "w", encoding="utf-8").write(rep)
    print(rep)


if __name__ == "__main__":
    main_()
