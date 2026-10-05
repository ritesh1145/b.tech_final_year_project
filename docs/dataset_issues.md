# Dataset Issues and Limitations

Measured on `upi_v2.csv` (15,000 rows) in `notebooks/01_eda.ipynb`.

## Quality checks
| Check | Result |
|---|---|
| Duplicate rows (excluding txn_id) | 0 |
| txn_id unique, rows sorted by time | yes |
| Missing values | only `receiver_vpa`: 217 rows, all Phishing SMS with no payment (expected) |
| Fraud rate | 10.08% (imbalanced, realistic order of magnitude) |

## Problems found and what was done
1. **v1 was unusable for graph and temporal work.** No user, device or full timestamp; 35% fraud rate. Replaced by v2.
2. **First v2 draft was too easy.** It used a closed set of 40 mule VPAs that never received honest payments, so a simple payee blacklist learned on training data scored precision 1.00 / recall 0.87 on the test period. Fix: 160 mule accounts with a lifecycle (active 8-20 days, then abandoned), and 79 of 151 fraud payees also receive legitimate payments. The blacklist now scores precision 0.00 / recall 0.00 on the last 15 days.
3. **Text overlap by design.** 86% of fraud has no URL/phone, 46% happens in daytime, stealth fraud looks like a normal payment.

## Known limitations (state these in the paper)
- **Synthetic data.** Fraud patterns are our assumptions from published scam typologies; real UPI data is not available. Absolute scores are optimistic; relative comparisons (ablation) are the claim.
- **`sender_header` is a strong shortcut.** 31% of fraud uses an unregistered header, 0% of legit does. Real spoofed SMS can use look-alike headers. Planned check: remove the feature and report the drop.
- **Generator-derived text flags.** `urgency_score` and `contains_url_or_phone` are computed by rules from the SMS, so a model partly rediscovers those rules.
- **`fraud_scenario` must never be a feature** (it encodes the label). It is used only for per-scenario error analysis.
- **Small closed world.** 400 users and one 90-day window. No seasonality, no real device fingerprints.
