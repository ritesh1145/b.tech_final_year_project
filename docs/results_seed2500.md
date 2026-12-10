# Extra test set: the 2,500 seed records through POST /api/analyze-sms

Data: `data/eval/seed_2500.csv` (2,500 SMS, 34.9% fraud), converted from the old v1 data by
`ml/convert_seed.py`. It was made by a different generator (other message templates, banks and amounts) and was
never used for training, tuning or thresholds. Model: `xgboost-text-v1` from `ml\models`
(config `config.yaml`), with the API's own bands. 2,500 requests in 52 s.

## Risk score and bands
| PR-AUC | ROC-AUC | Precision (High) | Recall (High) | F1 (High) | Precision (Medium+) | Recall (Medium+) | False alarms on legit (Medium+) |
|---|---|---|---|---|---|---|---|
| 0.800 | 0.846 | 0.741 | 0.639 | 0.686 | 0.505 | 0.897 | 0.471 |

## How often each old scenario is flagged
| fraud_scenario | rows | is_fraud | flagged_medium_plus | flagged_high | mean_score |
|---|---|---|---|---|---|
| Reverse-Payment/Collect Scam | 193 | 1 | 0.974 | 0.689 | 0.815 |
| Phishing/Account Block Scam | 363 | 1 | 0.972 | 0.829 | 0.921 |
| High-Value Unauthorized Drain | 169 | 1 | 0.781 | 0.343 | 0.662 |
| Subtle Low-Amount Fraud | 147 | 1 | 0.741 | 0.442 | 0.583 |
| Legitimate P2P Transfer | 231 | 0 | 0.866 | 0.498 | 0.714 |
| Legitimate High-Value Transfer | 211 | 0 | 0.834 | 0.308 | 0.690 |
| Legitimate Late-Night Transaction | 176 | 0 | 0.358 | 0.000 | 0.193 |
| Legitimate Retail Purchase | 914 | 0 | 0.337 | 0.016 | 0.206 |
| Legitimate Bill Reminder | 96 | 0 | 0.198 | 0.000 | 0.129 |

## Fraud type (fraud rows flagged Medium or higher, types C1 / C3 / C9 only)
Correct type: **0.905** of 744 rows.

| fraud_type | flagged rows | type correct | most common answer |
|---|---|---|---|
| C1 | 188 | 1.000 | C1 |
| C3 | 424 | 0.892 | C3 |
| C9 | 132 | 0.811 | C9 |

## Parser on the seed messages
Amount read correctly: **89.3%** of 2,500 SMS. Payee VPA read correctly: **100.0%**
of the 1,676 SMS that contain one.

## Reading
The seed messages are written differently from the v2/v3 training data, so this is the hardest test the SMS-only
model gets. Scenarios with a low flagged share show which message styles the training generator does not cover;
they are candidates for new templates (or for real labelled SMS) rather than for retuning on this set.
