# GraphSAGE results (time-based split, same as the XGBoost baselines)

Snapshot protocol: a transaction on day d sees only edges from days < d. No labels in the graph.
Mean ± std over 5 seeds. Threshold from validation. Primary metric: PR-AUC.

## Standalone GraphSAGE
| Model | PR_AUC | ROC_AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| GraphSAGE (graph + amount/time) | 0.873 ± 0.021 | 0.981 ± 0.005 | 0.852 ± 0.066 | 0.688 ± 0.049 | 0.758 ± 0.030 |
| GraphSAGE (graph structure only) | 0.746 ± 0.010 | 0.962 ± 0.004 | 0.794 ± 0.008 | 0.497 ± 0.031 | 0.611 ± 0.026 |

## Recall by fraud scenario (GraphSAGE with edge attributes, seed 42, test set)
| fraud_scenario | n_test_frauds | recall |
|---|---|---|
| Mule Fan-In | 60 | 0.45 |
| Phishing | 39 | 0.872 |
| Probe Then Drain | 26 | 0.577 |
| Rapid Burst | 36 | 0.75 |
| Shared-Device Ring | 17 | 1.0 |
| Stealth Fraud | 39 | 0.538 |
