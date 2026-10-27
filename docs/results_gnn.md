# GraphSAGE results (time-based split, same as the XGBoost baselines)

Snapshot protocol: a transaction on day d sees only edges from days < d. No labels in the graph.
Mean ± std over 3 seeds. Threshold from validation. Primary metric: PR-AUC.

## Standalone GraphSAGE
| Model | PR_AUC | ROC_AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| GraphSAGE (graph + amount/time) | 0.876 ± 0.019 | 0.983 ± 0.004 | 0.826 ± 0.051 | 0.708 ± 0.068 | 0.758 ± 0.021 |
| GraphSAGE (graph structure only) | 0.742 ± 0.007 | 0.960 ± 0.003 | 0.775 ± 0.011 | 0.515 ± 0.045 | 0.617 ± 0.031 |

## Recall by fraud scenario (GraphSAGE with edge attributes, seed 42, test set)
| fraud_scenario | n_test_frauds | recall |
|---|---|---|
| Mule Fan-In | 60 | 0.683 |
| Phishing | 39 | 0.923 |
| Probe Then Drain | 26 | 0.654 |
| Rapid Burst | 36 | 0.778 |
| Shared-Device Ring | 17 | 1.0 |
| Stealth Fraud | 39 | 0.59 |

## Dataset v3, live scoring and Experiment F
Re-run on dataset v3, with edge importance (`ml/graph/edge_importance.py`), the Redis embedding cache
(`ml/graph/embedding_cache.py`), live head-only scoring (`ml/graph/live_score.py`) and Experiment F
(`ml/graph/experiment_f.py`): see [v3/results_gnn.md](v3/results_gnn.md). Experiment F needs `scenario_id`, which only v3 has.
