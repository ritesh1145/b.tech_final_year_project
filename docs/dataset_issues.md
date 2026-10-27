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
4. **v2 failed the guide's "too easy" test (fixed in v3).** The single rule "payee UPI id contains a scam word" scored F1 0.605
   on the v2 test period, because `generate_v2.py` gave 35% of mule accounts scam-looking names (`refunddesk12@upi`).
   Fix in `ml/generate_v3.py`: only ~5% of mules get such names, and legitimate payees such as `flipkart.refund@axisbank`,
   `jiofiber.support@icici` and `nsdl.kyc@sbi` contain the same words. On v3 that rule scores F1 0.083 and the best single
   rule is 0.222 (`docs/v3/results_evaluation.md`). The v2 file and results are kept unchanged for the report.

## Known limitations (state these in the paper)
- **Synthetic data.** Fraud patterns are our assumptions from published scam typologies; real UPI data is not available. Absolute scores are optimistic; relative comparisons (ablation) are the claim.
- **`sender_header` is a strong shortcut.** 31% of fraud uses an unregistered header, 0% of legit does. Real spoofed SMS can use look-alike headers. Planned check: remove the feature and report the drop.
- **Generator-derived text flags.** `urgency_score` and `contains_url_or_phone` are computed by rules from the SMS, so a model partly rediscovers those rules.
- **`fraud_scenario` must never be a feature** (it encodes the label). It is used only for per-scenario error analysis.
- **Small closed world.** 400 users and one 90-day window. No seasonality, no real device fingerprints.

## Dataset v3 (`upi_v3.csv`, `ml/generate_v3.py`)
| Check | Result |
|---|---|
| Rows / users / days | 30,000 / 1,000 (+59 mule-ring accounts) / 180 |
| Fraud rate | 7.39% stored label = 5.58% true fraud + 2% label noise (600 flipped rows, ids in `upi_v3_noise_ids.csv`) |
| Every true-fraud row has a fraud_type | yes (C1-C9 all present; 0 missing) |
| Best single rule F1 on the test period | 0.222 (must be < 0.5) |
| Payee blacklist from training fraud, test period | precision 0.019, recall 0.147, F1 0.034 |
| Missing values | only `receiver_vpa`: 163 rows (phishing and job-scam lures without a payment) |

v3-specific limitations:
- **Label noise is uniform** (2% of all rows), so ~25% of the positive labels are flipped legit rows. This dominates the
  score drop (XGBoost A+B+C test PR-AUC 0.936 on true labels vs 0.731 on stored labels). Real noise is more likely
  missed fraud than false reports; `--noise` can be changed in the generator.
- **QR swap (C5) is nearly undetectable** from these features (recall 0.13): the SMS shows the usual shop name and
  only the payee VPA differs. A "merchant name in SMS vs payee" feature would need a merchant directory.
- **Mule forwarding rows** are labelled fraud (C8) although the sender is the mule, not a victim; they model the
  bank-side view of the ring.
- `user_vpa`, `txn_type`, `channel` are new observable columns; only `user_vpa` (graph) and `txn_type` (debit filter in
  `g_vpa_out_txn_24h`) are used so far, so v2 and v3 use the same feature set apart from that one graph feature.
