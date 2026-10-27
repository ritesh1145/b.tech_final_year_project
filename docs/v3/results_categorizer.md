# Experiment I - can the system name the fraud type?

Test set: 282 fraud rows from days 150-179 (classifiers trained on fraud rows from days 0-149).
Labels are the generator's `fraud_type` column (dataset v3, C1-C9); label-noise rows (is_fraud flipped, fraud_type none) are left out.
Rules only: a row where no rule fires counts as wrong. Combined: rules win, then the classifier
if its top probability >= 0.5, otherwise the SHAP fallback (graph -> C8, amount -> C9).

Caveat: C1 is defined by collect-request wording, which is also the C1 rule, so the C1 rule is
precise by construction. Real data would need human-labelled categories.

## Text-only (pasted SMS, 10 features)
| Method | Macro_F1 | Accuracy | Note |
|---|---|---|---|
| Rules only | 0.294 | 0.266 | rules fire on 27% of fraud rows |
| Model only | 0.635 | 0.635 |  |
| Combined (rules > model > SHAP) | 0.621 | 0.585 | model 162, rule 75, shap 45 |

Per type:
| fraud_type | name | n_test | F1_combined |
|---|---|---|---|
| C1 | Collect-request scam | 34 | 1.0 |
| C2 | Fake payment proof | 14 | 0.692 |
| C3 | Phishing / KYC scam | 42 | 0.821 |
| C4 | Impersonation | 22 | 0.356 |
| C5 | QR code swap | 8 | 1.0 |
| C6 | Account takeover | 80 | 0.58 |
| C7 | Investment / job scam | 5 | 0.429 |
| C8 | Mule network | 59 | 0.375 |
| C9 | High-value anomaly | 18 | 0.333 |

Confusion matrix (combined):
| true \ predicted | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 |
|---|---|---|---|---|---|---|---|---|---|
| C1 | 34 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 0 | 9 | 0 | 2 | 0 | 1 | 1 | 1 | 0 |
| C3 | 0 | 2 | 32 | 0 | 0 | 2 | 0 | 3 | 3 |
| C4 | 0 | 0 | 0 | 8 | 0 | 6 | 0 | 3 | 5 |
| C5 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| C6 | 0 | 0 | 4 | 3 | 0 | 38 | 4 | 10 | 21 |
| C7 | 0 | 0 | 0 | 1 | 0 | 1 | 3 | 0 | 0 |
| C8 | 0 | 1 | 0 | 9 | 0 | 2 | 1 | 18 | 28 |
| C9 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 2 | 15 |

## Full context (A+B+C, 37 features)
| Method | Macro_F1 | Accuracy | Note |
|---|---|---|---|
| Rules only | 0.335 | 0.33 | rules fire on 33% of fraud rows |
| Model only | 0.936 | 0.926 |  |
| Combined (rules > model > SHAP) | 0.928 | 0.918 | model 184, rule 93, shap 5 |

Per type:
| fraud_type | name | n_test | F1_combined |
|---|---|---|---|
| C1 | Collect-request scam | 34 | 1.0 |
| C2 | Fake payment proof | 14 | 0.963 |
| C3 | Phishing / KYC scam | 42 | 0.951 |
| C4 | Impersonation | 22 | 0.792 |
| C5 | QR code swap | 8 | 1.0 |
| C6 | Account takeover | 80 | 0.909 |
| C7 | Investment / job scam | 5 | 0.909 |
| C8 | Mule network | 59 | 0.883 |
| C9 | High-value anomaly | 18 | 0.947 |

Confusion matrix (combined):
| true \ predicted | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 |
|---|---|---|---|---|---|---|---|---|---|
| C1 | 34 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 0 | 13 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| C3 | 0 | 0 | 39 | 0 | 0 | 1 | 0 | 1 | 1 |
| C4 | 0 | 0 | 0 | 19 | 0 | 2 | 0 | 1 | 0 |
| C5 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| C6 | 0 | 0 | 0 | 3 | 0 | 70 | 1 | 5 | 1 |
| C7 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 |
| C8 | 0 | 0 | 1 | 4 | 0 | 1 | 0 | 53 | 0 |
| C9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
