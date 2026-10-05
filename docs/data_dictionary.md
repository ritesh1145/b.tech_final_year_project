# Data Dictionary - `data/raw/upi_v2.csv`

Synthetic UPI transaction-SMS dataset (generator: `ml/generate_v2.py`, seed 42).
15,000 rows | 90 days (from 2026-04-01) | 400 users | ~900 payee VPAs | ~440 devices | ~10% fraud.

| Column | Type | Example | Meaning | Use |
|---|---|---|---|---|
| txn_id | str | T000123 | Unique id, assigned after sorting by time | key |
| timestamp | datetime | 2026-05-03 14:22:10 | When the SMS/transaction happened | time split, features |
| user_id | str | U0042 | Account owner (graph node User) | history + graph features, never a raw feature |
| receiver_vpa | str / null | swiggy@icici | Payee UPI id (graph node VPA). Null for phishing SMS that carry no payment | graph features |
| device_id | str | D0042 | Device used (graph node Device). `F####` = fraud-ring device | graph features |
| sender_header | str | AD-HDFCBK | SMS sender id | feature (header type) |
| sms_text | str | Rs.450.00 debited from ... | Raw SMS body | parsed into features |
| amount | float | 450.0 | Amount in INR (0 for phishing SMS without payment) | feature |
| app | str | GPay | UPI app used | feature (one-hot) |
| contains_url_or_phone | int 0/1 | 1 | Regex flag computed from `sms_text` | feature |
| urgency_score | int 1-5 | 4 | Keyword-tier urgency computed from `sms_text` | feature |
| fraud_scenario | str | Mule Fan-In | Generator's scenario label | **analysis only - never a feature** |
| is_fraud | int 0/1 | 1 | Target label | target |

## Scenarios
Legit: Regular Payment, New Merchant, New P2P, High-Value Transfer, Bill Reminder.
Fraud: Mule Fan-In, Rapid Burst, Shared-Device Ring, Probe Then Drain, Phishing, Stealth Fraud.

## Derived feature tables
- `data/processed/graph_features.csv` - 8 `g_*` graph features (Pareekshit).
- `data/processed/features.csv` - 22 `a_*` (SMS-observable) + 6 `b_*` (per-user history) + 8 `g_*` features, plus txn_id, timestamp, is_fraud, fraud_scenario.
  All history and graph features use only transactions strictly earlier than the row being scored.
