"""
convert_seed.py - brings the old 2,500-record dataset (data/raw/seed_2500.csv, the v1 data written before the
v2/v3 generators) into the current schema, so it can be used as an EXTRA TEST SET (guide, Phase 1:
"fix your existing 2,500 records to the same schema and keep them as an extra test set").

The seed data was made by a different generator, with different message templates, banks and amounts, so it
tests whether the SMS-only model generalises beyond the data it was trained on. It has no user, device or
timestamp, so only the pasted-SMS path (/api/analyze-sms, text-only model) can be tested on it.

Changes:
  - column names as in data/raw/upi_v*.csv: vpa -> receiver_vpa; txn_id S00001.. added
  - fraud_type (C1-C9) added from the old scenario names:
        Phishing/Account Block Scam    -> C3  phishing / KYC
        Reverse-Payment/Collect Scam   -> C1  collect-request scam
        High-Value Unauthorized Drain  -> C9  high-value anomaly
        Subtle Low-Amount Fraud        -> C3  when the SMS carries a link or phone number (fake mandate / "verify"
                                              message), otherwise left untyped ("unknown"; excluded from type scores)
        Legitimate *                   -> none
  - the old precomputed flags (is_night_transaction, is_high_amount, is_new_vpa) are dropped: the API computes its
    own features from the SMS text, so the test does not depend on them
The raw file is not changed.

Run from the repo root:  python ml/convert_seed.py        Out: data/eval/seed_2500.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "data/raw/seed_2500.csv", ROOT / "data/eval/seed_2500.csv"
TYPE = {"Phishing/Account Block Scam": "C3", "Reverse-Payment/Collect Scam": "C1",
        "High-Value Unauthorized Drain": "C9"}


def fraud_type(row):
    if not row.is_fraud:
        return "none"
    if row.fraud_scenario == "Subtle Low-Amount Fraud":
        return "C3" if row.contains_url_or_phone else "unknown"
    return TYPE.get(row.fraud_scenario, "unknown")


def main():
    d = pd.read_csv(SRC)
    out = pd.DataFrame({
        "txn_id": [f"S{i:05d}" for i in range(1, len(d) + 1)],
        "sender_header": d.sender_header, "sms_text": d.sms_text, "amount": d.amount, "hour": d.hour,
        "receiver_vpa": d.vpa, "app": d.app, "fraud_scenario": d.fraud_scenario, "is_fraud": d.is_fraud,
        "contains_url_or_phone": d.contains_url_or_phone, "urgency_score": d.urgency_score,
    })
    out["fraud_type"] = out.apply(fraud_type, axis=1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(out):,} rows, {out.is_fraud.mean():.1%} fraud")
    print(out.fraud_type.value_counts().to_string())


if __name__ == "__main__":
    main()
