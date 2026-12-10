# Extra test set: the 2,500 seed records through POST /api/analyze-sms

Data: `data/eval/seed_2500.csv` (2,500 SMS, 34.9% fraud), converted from the old v1 data by
`ml/convert_seed.py`. It was made by a different generator (other message templates, banks and amounts) and was
never used for training, tuning or thresholds. Model: `xgboost-text-v1` from `ml\models\v3`
(config `config_v3.yaml`), with the API's own bands. 2,500 requests in 55 s.

## Risk score and bands
| PR-AUC | ROC-AUC | Precision (High) | Recall (High) | F1 (High) | Precision (Medium+) | Recall (Medium+) | False alarms on legit (Medium+) |
|---|---|---|---|---|---|---|---|
| 0.654 | 0.618 | 0.778 | 0.447 | 0.568 | 0.318 | 0.655 | 0.754 |

## How often each old scenario is flagged
| fraud_scenario | rows | is_fraud | flagged_medium_plus | flagged_high | mean_score |
|---|---|---|---|---|---|
| Phishing/Account Block Scam | 363 | 1 | 0.967 | 0.782 | 0.870 |
| Reverse-Payment/Collect Scam | 193 | 1 | 0.788 | 0.477 | 0.710 |
| Subtle Low-Amount Fraud | 147 | 1 | 0.361 | 0.095 | 0.302 |
| High-Value Unauthorized Drain | 169 | 1 | 0.089 | 0.000 | 0.060 |
| Legitimate P2P Transfer | 231 | 0 | 0.900 | 0.463 | 0.679 |
| Legitimate Late-Night Transaction | 176 | 0 | 0.812 | 0.000 | 0.334 |
| Legitimate Bill Reminder | 96 | 0 | 0.802 | 0.000 | 0.337 |
| Legitimate Retail Purchase | 914 | 0 | 0.789 | 0.004 | 0.335 |
| Legitimate High-Value Transfer | 211 | 0 | 0.370 | 0.000 | 0.241 |

## Fraud type (fraud rows flagged Medium or higher, types C1 / C3 / C9 only)
Correct type: **0.837** of 553 rows.

| fraud_type | flagged rows | type correct | most common answer |
|---|---|---|---|
| C1 | 152 | 1.000 | C1 |
| C3 | 386 | 0.782 | C3 |
| C9 | 15 | 0.600 | C9 |

## Parser on the seed messages
Amount read correctly: **89.3%** of 2,500 SMS. Payee VPA read correctly: **100.0%**
of the 1,676 SMS that contain one.

## Reading
The seed messages are written differently from the v2/v3 training data, so this is the hardest test the SMS-only
model gets. Scenarios with a low flagged share show which message styles the training generator does not cover;
they are candidates for new templates (or for real labelled SMS) rather than for retuning on this set.
