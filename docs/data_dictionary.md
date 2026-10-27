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

---

# Data Dictionary - `data/raw/upi_v3.csv` (dataset v3)

Generator: `ml/generate_v3.py -n 30000 --users 1000 --days 180 --seed 42` (seeded: the same command always gives the same file).
30,000 rows | 180 days (2026-04-01 to 2026-09-27) | 1,000 users + 59 mule-ring accounts | ~2,300 payee VPAs | ~1,100 devices.
Fraud rate 7.4% on the stored label (5.6% true fraud + 2% label noise, see below). Config: `config_v3.yaml`.

Every v2 column above is kept with the same name and meaning, with two clarifications:
- `receiver_vpa` is the **counterparty**: the payee for debits and collect requests, the payer for credits. Null for SMS without a payment (phishing, job-scam lures).
- `amount` for a credit is the amount the SMS *claims* was credited (for C2 fake payment proof, no money really arrived).

New columns:

| Column | Type | Example | Meaning | Use |
|---|---|---|---|---|
| user_vpa | str | priya.4521@okaxis | The account holder's own VPA. Lets the graph see money a payee sends on (mule forwarding) | graph only (user <-> own-VPA edge, `g_vpa_out_txn_24h`) |
| txn_type | str | debit | `debit`, `credit`, `collect` (a collect request the user must approve) or `alert` (SMS with no transaction: bill reminder, phishing, job-scam lure) | graph feature filter (only debits count as money sent) |
| channel | str | qr | `qr`, `link`, `collect` or `manual` | analysis (not a model feature yet) |
| fraud_type | str | C8 | Guide category C1-C9, `none` for legitimate rows | **categoriser label only - never a feature** |
| scenario_id | str | RING07 / S00042 | Same id for every row of one fraud event (all victims and every forwarding hop of a mule ring share `RING..`; other events `S.....`); `none` for legit | **Experiment F ground truth only - never a feature** |

Label noise: `is_fraud` is flipped on a random 2% of rows (600). Their txn_ids and true labels are in
`data/raw/upi_v3_noise_ids.csv` (`txn_id, true_is_fraud`), never in the main file. A flipped legit row keeps
`fraud_type = none`, so "fraud rows with a type" = true fraud.

## v3 scenarios
| fraud_type | Scenario(s) | What happens |
|---|---|---|
| C1 | Mule Fan-In / Mule Ring (collect SMS) | "Enter UPI PIN to receive" collect request from a mule |
| C2 | Fake Payment Proof | "credited" SMS from a 10-digit number, no real credit; 60% then "return the extra" to the scammer |
| C3 | Phishing | KYC / blocked-account SMS with link or phone; 35% followed by a drain |
| C4 | Stealth Fraud | one ordinary-looking daytime payment to a mule |
| C5 | QR Swap | 2-5 regular customers of a shop pay a personal VPA; SMS still shows the shop name |
| C6 | Rapid Burst, Shared-Device Ring | account takeover: burst of debits, or one fraud device driving several accounts |
| C7 | Investment Scam | optional job/crypto lure, 1-2 small real credits back, then 3-5 GROWING payments to the same new payee over days |
| C8 | Mule Fan-In, Mule Ring, Mule Forwarding | 10-20 rings (19 with seed 42) of 3-6 accounts, active 8-20 days; victims pay a collector, which forwards 85-98% to 1-2 ring accounts within 2-25 min, sometimes a second hop |
| C9 | Probe Then Drain | Rs 1-10 test debit, then a large drain |

Legit (hard negatives): Regular Payment (45% of merchant ones by QR), New Merchant (incl. small shops with personal VPAs), New P2P (12% to an account that is also a mule),
High-Value Transfer, Bill Reminder, Credit (friends), Refund Credit (`flipkart.refund@axisbank`, ...), Salary Credit,
Collect Request (IRCTC, Amazon Pay, ...), Family Fan-Out (3-4 family payments within minutes), Late-Night Food.
Also: 3% of legit SMS come from bank short codes (not a registered header), ~4% of users share a family device,
and legit payees such as `jiofiber.support@icici`, `cred.rewards@axis`, `nsdl.kyc@sbi` contain scam-like words.
Only ~5% of mule accounts have scam-looking names.

## v3 derived tables (`config_v3.yaml`)
- `data/processed/v3/graph_features.csv` - the 8 v2 `g_*` features + `g_vpa_out_txn_24h` (debits the payee's own account sent in the last 24 h, before t).
- `data/processed/v3/features.csv` - 22 `a_*` + 6 `b_*` + 9 `g_*` features.
