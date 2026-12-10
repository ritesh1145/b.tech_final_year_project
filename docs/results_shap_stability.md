# SHAP explanation stability

Script: `ml/evaluation/shap_stability.py`. Test period (days 75-89). Checks = test transactions the deployed
model scores Medium or higher (the ones whose risk card shows reasons). Top-3 reasons, as on the card.

## 1. Correctness
TreeSHAP is exact for tree models: the base value plus the SHAP values must add up to the model output.
| model | checks | max |base + sum(SHAP) - log-odds| |
|---|---|---|
| text-only (10 features) | 452 | 6.7e-06 |
| full A+B+C (36 features) | 231 | 8.6e-06 |

Pitfall found while writing this check: in shap 0.54.1, `TreeExplainer.expected_value` is 0 until
`shap_values()` has been called once. The API reads it after the call (`ml_service._shap`), so the base value
on the risk card is correct; code that reads it first would be off by the base value (0.21 / 0.63 log-odds here).

## 2. Same data, different random seed (5 retrained models vs the deployed one)
The training uses random row and column subsampling, so a retrained model is a slightly different model.
Mean ± std over the 5 seeds.

| model | checks | top-1 same | top-3 overlap | rank correlation |
|---|---|---|---|---|
| text-only (10 features) | 452 | 0.902 ± 0.016 | 0.844 ± 0.015 | 0.968 ± 0.003 |
| full A+B+C (36 features) | 231 | 0.839 ± 0.025 | 0.863 ± 0.009 | 0.942 ± 0.003 |

Global feature ranking (mean |SHAP| over the checks), deployed model vs each seed:

| model | global ranking correlation | deployed top-5 features in every seed's top-5 |
|---|---|---|
| text-only (10 features) | 0.994 | 5 / 5 |
| full A+B+C (36 features) | 0.988 | 4 / 5 |

## 3. Small input changes (amounts +-5%, hours since last payment +-10%; 10 draws per check)
| model | checks | top-1 same | top-3 overlap | rank correlation | mean |score change| | risk band changes |
|---|---|---|---|---|---|---|
| text-only (10 features) | 452 | 0.893 | 0.926 | 0.987 | 0.0415 | 10.88% |
| full A+B+C (36 features) | 231 | 0.976 | 0.987 | 0.997 | 0.0036 | 1.08% |

**How to read it.** Top-1 same = share of checks whose first reason is unchanged. Top-3 overlap = Jaccard of the
top-3 feature sets (1.0 identical, 0.5 = two of three shared). Rank correlation = Spearman of |SHAP| over all
features of the check.
