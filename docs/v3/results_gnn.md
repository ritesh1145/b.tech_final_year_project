# GraphSAGE results (time-based split, same as the XGBoost baselines)

Snapshot protocol: a transaction on day d sees only edges from days < d. No labels in the graph.
Mean ± std over 5 seeds. Threshold from validation. Primary metric: PR-AUC.

## Standalone GraphSAGE
| Model | PR_AUC | ROC_AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| GraphSAGE (graph + amount/time) | 0.688 ± 0.012 | 0.868 ± 0.003 | 0.773 ± 0.019 | 0.624 ± 0.014 | 0.690 ± 0.008 |
| GraphSAGE (graph structure only) | 0.624 ± 0.016 | 0.859 ± 0.003 | 0.676 ± 0.039 | 0.573 ± 0.022 | 0.619 ± 0.018 |

## Recall by fraud scenario (GraphSAGE with edge attributes, seed 42, test set)
| fraud_scenario | n_test_frauds | recall |
|---|---|---|
| Fake Payment Proof | 14 | 0.857 |
| Investment Scam | 5 | 0.2 |
| Legit Bill Reminder | 3 | 0.0 |
| Legit Collect Request | 1 | 0.0 |
| Legit Credit | 1 | 0.0 |
| Legit Family Fan-Out | 3 | 0.0 |
| Legit High-Value Transfer | 5 | 0.4 |
| Legit Late-Night Food | 3 | 0.0 |
| Legit New Merchant | 12 | 0.0 |
| Legit New P2P | 6 | 0.0 |
| Legit Refund Credit | 1 | 0.0 |
| Legit Regular Payment | 54 | 0.0 |
| Legit Salary Credit | 2 | 0.0 |
| Mule Fan-In | 62 | 1.0 |
| Mule Forwarding | 21 | 1.0 |
| Mule Ring | 10 | 0.5 |
| Phishing | 42 | 0.952 |
| Probe Then Drain | 18 | 0.611 |
| QR Swap | 8 | 0.25 |
| Rapid Burst | 32 | 0.406 |
| Shared-Device Ring | 48 | 1.0 |
| Stealth Fraud | 22 | 0.636 |

"Legit ..." rows are payments that look like a normal scenario but carry a fraud label: flipped labels from the
generator's label noise (the noise ids file next to the raw data); the graph has no fraud structure to find for them.

## Related results
- Tuning (hidden size, layers, neighbours, learning rate; chosen on validation PR-AUC): `results_gnn_tuning.md`
- Quality of the edge explanations per fraud scenario (hit@5, fidelity): `results_explanation_quality.md`
- GraphSAGE fused with XGBoost, offline and live in the API: `results_fusion.md`, `results_live_graph.md`
- Ranking quality for a review list: `results_precision_at_k.md`
- Example fraud subgraphs from the data: `images/example_graph.png` (one file per panel: `images/example_graph_*.png`,
  drawn by `ml/graph/draw_example_graph.py`)

## Experiment F - edge importance vs true mule rings
Run 11 Dec 2026, `ml/graph/experiment_f.py`, mean ± std over GraphSAGE seeds [42, 43, 44, 45, 46] (each model
trained with the deployed settings). Test PR-AUC of the models: seed 42 0.686 (deployed graphsage.pt); seed 43 0.669 (trained here); seed 44 0.685 (trained here); seed 45 0.701 (trained here); seed 46 0.708 (trained here).
Candidates are ranked by GraphSAGE edge importance (gradient saliency); the snapshot holds only edges from earlier
days, so same-day forwards are never visible.

**Test days** (150-179): 21 mule-ring fraud transactions with at least one neighbour in their
2-hop snapshot graph (median 9 candidate nodes).

| Ground truth | precision@3 | precision@5 | precision@10 | random ranking |
|---|---|---|---|---|
| ring accounts (strict) | 0.683 ± 0.080 | 0.594 ± 0.045 | 0.456 ± 0.016 | 0.342 ± 0.000 |
| ring event incl. other victims (broad) | 0.794 ± 0.020 | 0.789 ± 0.017 | 0.734 ± 0.019 | 0.529 ± 0.000 |

By row type (test days, strict ground truth):
| scenario | n | strict p@3 | strict p@5 | strict p@10 |
|---|---|---|---|---|
| Mule Forwarding | 11 | 1.000 ± 0.000 | 0.855 ± 0.000 | 0.651 ± 0.000 |
| Mule Ring | 10 | 0.333 ± 0.169 | 0.308 ± 0.095 | 0.242 ± 0.034 |

**Validation + test days** (120-179, more transactions; the model never trains on these days):
46 transactions (median 808 candidate nodes).

| Ground truth | precision@3 | precision@5 | precision@10 | random ranking |
|---|---|---|---|---|
| ring accounts (strict) | 0.575 ± 0.053 | 0.497 ± 0.034 | 0.395 ± 0.016 | 0.304 ± 0.000 |
| ring event incl. other victims (broad) | 0.667 ± 0.009 | 0.655 ± 0.018 | 0.595 ± 0.013 | 0.440 ± 0.000 |
