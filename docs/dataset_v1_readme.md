# UPI / Banking SMS Fraud Dataset

Synthetic dataset of Indian UPI & banking SMS messages (legitimate + fraudulent)
for training and **SHAP-based explainability** of an SMS fraud-detection model.

- **Rows:** 2,500 (regenerable at any size)
- **Class balance:** ~65% legitimate (`is_fraud=0`), ~35% fraud (`is_fraud=1`)
- **Generator:** [`generate_upi_sms_dataset.py`](generate_upi_sms_dataset.py) (seed=42, reproducible)
- **Regenerate:** `python generate_upi_sms_dataset.py -n 5000 -o my_data.csv --seed 7`

## Schema (13 columns)

| # | Column | Type | Description |
|---|--------|------|-------------|
| 1 | `sms_text` | string | Raw incoming SMS text |
| 2 | `sender_header` | string | DLT sender header (`AD-HDFCBK`, `VK-SBIUPI`, …) or suspicious 10-digit/alphanumeric ID for fraud |
| 3 | `amount` | float | Extracted transaction value in INR (`0.00` when the SMS states no amount, e.g. pure KYC phishing) |
| 4 | `hour` | int | Transaction hour, 0–23 |
| 5 | `vpa` | string | Recipient Virtual Payment Address, or `None` for collect/phishing messages with no payee VPA |
| 6 | `app` | string | GPay / PhonePe / Paytm / BHIM / AmazonPay / Cred / Unknown |
| 7 | `is_night_transaction` | int | 1 if `hour` in [22:00, 06:00), else 0 |
| 8 | `is_high_amount` | int | 1 if `amount` > 50,000, else 0 |
| 9 | `is_new_vpa` | int | 1 if `vpa` is **not** in the trusted merchant registry (0 when `vpa`=`None`) |
| 10 | `contains_url_or_phone` | int | 1 if text has a phishing URL (bit.ly, tinyurl, `.apk`, IP link, scam TLD) or an unverified 10-digit callback number. Toll-free 1800/1860 numbers do **not** trip this |
| 11 | `urgency_score` | int | 1–5 panic scale from keyword tiers ("blocked immediately", "KYC expired", "within 24 hours", …) |
| 12 | `fraud_scenario` | string | Transaction archetype (see below) |
| 13 | `is_fraud` | int | **Target label** — 1 = fraud, 0 = legitimate |

> Columns 7–11 are **derived from the text/metadata by the generator**, never hand-set,
> so the labels remain internally consistent (verified: 0 flag inconsistencies).

## Scenario archetypes (`fraud_scenario`)

**Legitimate (`is_fraud=0`)**
- `Legitimate Retail Purchase` — ₹10–5,000 to trusted merchants during normal hours
- `Legitimate High-Value Transfer` — ₹50k–1L rent / hospital / electronics (day/evening)
- `Legitimate Late-Night Transaction` — small medical/food payments at night
- `Legitimate P2P Transfer` — personal transfers to `@ok*` handles (new VPAs, no panic)
- `Legitimate Bill Reminder` — utility bills with mild "avoid late fee" wording

**Fraud (`is_fraud=1`)**
- `Phishing/Account Block Scam` — KYC/PAN/electricity urgency + malicious link or number
- `High-Value Unauthorized Drain` — ₹60k–1.9L night transfers to suspicious VPAs
- `Subtle Low-Amount Fraud` — ₹1–₹499 validity-test debits / autopay / card-auth probes
- `Reverse-Payment/Collect Scam` — "enter UPI PIN to receive" cashback/lottery/OLX traps

## Why this is good for SHAP (correlation-breaking)

No single heuristic separates the classes — SHAP must weigh feature *combinations*:

| Hard case | Count |
|-----------|------:|
| LEGIT with `is_high_amount=1` | 211 |
| LEGIT with `is_night_transaction=1` | 326 |
| LEGIT with `is_new_vpa=1` | 522 |
| FRAUD with `is_high_amount=0` | 655 |
| FRAUD with `contains_url_or_phone=0` | 370 |
| FRAUD with `is_night_transaction=0` | 585 |
| FRAUD with `urgency_score<=2` | 436 |

The clearest examples: **high-value drains** arrive as genuine-looking bank debit alerts
(no URL, urgency=1) revealed only by VPA + amount + time; **micro-debits** stay under the
high-amount rule; **collect scams** carry low urgency. This forces a real model — and its
SHAP explanations — to reason beyond any one red flag.

## Text realism

Varied currency notation (`Rs.`, `Rs `, `INR`, `₹`), Indian comma grouping (`1,50,000.00`),
timestamp formats (`14:30:12`, `02:15 PM`, `23:45`, `03/05/2024`), and 12-digit UPI
reference styles (`UPI Ref 429381029384`, `Txn ID: AX982341`, `Ref No 394820194820`).
