# Experiment I - can the system name the fraud type?

Test set: 217 fraud rows from days 75-89 (classifiers trained on fraud rows from days 0-74).
Labels come from `ml/categorize/taxonomy.py` (our 6 scenarios mapped to C-types).
Rules only: a row where no rule fires counts as wrong. Combined: rules win, then the classifier
if its top probability >= 0.5, otherwise the SHAP fallback (graph -> C8, amount -> C9).

Caveat: C1 is defined by collect-request wording, which is also the C1 rule, so the C1 rule is
precise by construction. Real data would need human-labelled categories.

## Text-only (pasted SMS, 10 features)
| Method | Macro_F1 | Accuracy | Note |
|---|---|---|---|
| Rules only | 0.309 | 0.304 | rules fire on 30% of fraud rows |
| Model only | 0.733 | 0.747 |  |
| Combined (rules > model > SHAP) | 0.711 | 0.733 | model 140, rule 66, shap 11 |

Per type:
| fraud_type | name | n_test | F1_combined |
|---|---|---|---|
| C1 | Collect-request scam | 37 | 1.0 |
| C3 | Phishing / KYC scam | 39 | 0.822 |
| C4 | Impersonation | 39 | 0.709 |
| C6 | Account takeover | 53 | 0.692 |
| C8 | Mule network | 23 | 0.4 |
| C9 | High-value anomaly | 26 | 0.643 |

Confusion matrix (combined):
| true \ predicted | C1 | C3 | C4 | C6 | C8 | C9 |
|---|---|---|---|---|---|---|
| C1 | 37 | 0 | 0 | 0 | 0 | 0 |
| C3 | 0 | 30 | 0 | 2 | 5 | 2 |
| C4 | 0 | 0 | 28 | 7 | 3 | 1 |
| C6 | 0 | 0 | 7 | 37 | 4 | 5 |
| C8 | 0 | 2 | 5 | 3 | 9 | 4 |
| C9 | 0 | 2 | 0 | 5 | 1 | 18 |

## Full context (A+B+C, 36 features)
| Method | Macro_F1 | Accuracy | Note |
|---|---|---|---|
| Rules only | 0.413 | 0.415 | rules fire on 41% of fraud rows |
| Model only | 0.977 | 0.977 |  |
| Combined (rules > model > SHAP) | 0.977 | 0.977 | model 127, rule 90 |

Per type:
| fraud_type | name | n_test | F1_combined |
|---|---|---|---|
| C1 | Collect-request scam | 37 | 1.0 |
| C3 | Phishing / KYC scam | 39 | 1.0 |
| C4 | Impersonation | 39 | 0.963 |
| C6 | Account takeover | 53 | 0.962 |
| C8 | Mule network | 23 | 0.955 |
| C9 | High-value anomaly | 26 | 0.981 |

Confusion matrix (combined):
| true \ predicted | C1 | C3 | C4 | C6 | C8 | C9 |
|---|---|---|---|---|---|---|
| C1 | 37 | 0 | 0 | 0 | 0 | 0 |
| C3 | 0 | 39 | 0 | 0 | 0 | 0 |
| C4 | 0 | 0 | 39 | 0 | 0 | 0 |
| C6 | 0 | 0 | 2 | 50 | 0 | 1 |
| C8 | 0 | 0 | 1 | 1 | 21 | 0 |
| C9 | 0 | 0 | 0 | 0 | 0 | 26 |
