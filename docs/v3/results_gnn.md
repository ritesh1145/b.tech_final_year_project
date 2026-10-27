# GraphSAGE results (time-based split, same as the XGBoost baselines)

Snapshot protocol: a transaction on day d sees only edges from days < d. No labels in the graph.
Mean ± std over 3 seeds. Threshold from validation. Primary metric: PR-AUC.

## Standalone GraphSAGE
| Model | PR_AUC | ROC_AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| GraphSAGE (graph + amount/time) | 0.684 ± 0.011 | 0.866 ± 0.002 | 0.787 ± 0.005 | 0.617 ± 0.014 | 0.691 ± 0.009 |
| GraphSAGE (graph structure only) | 0.624 ± 0.021 | 0.858 ± 0.001 | 0.639 ± 0.054 | 0.613 ± 0.019 | 0.625 ± 0.034 |

## Recall by fraud scenario (GraphSAGE with edge attributes, seed 42, test set)
| fraud_scenario | n_test_frauds | recall |
|---|---|---|
| Fake Payment Proof | 14 | 0.857 |
| Investment Scam | 5 | 0.4 |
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
| Mule Ring | 10 | 0.8 |
| Phishing | 42 | 0.976 |
| Probe Then Drain | 18 | 0.833 |
| QR Swap | 8 | 0.125 |
| Rapid Burst | 32 | 0.312 |
| Shared-Device Ring | 48 | 1.0 |
| Stealth Fraud | 22 | 0.636 |

## Experiment F - edge importance vs true mule rings
Test-period fraud transactions of the mule rings (scenario_id RING..): 21 of 31
have at least one neighbour in their 2-hop snapshot graph (median 9 candidate nodes).
Candidates are ranked by GraphSAGE edge importance (gradient saliency); the snapshot holds only
edges from earlier days, so same-day forwards are never visible.

| Ground truth | precision@3 | precision@5 | precision@10 | random ranking |
|---|---|---|---|---|
| ring accounts (strict) | 0.603 | 0.495 | 0.446 | 0.342 |
| ring event incl. other victims (broad) | 0.762 | 0.762 | 0.729 | 0.529 |

By row type (strict ground truth):
| scenario | n | strict p@3 | strict p@5 | strict p@10 |
|---|---|---|---|---|
| Mule Forwarding | 11 | 1.000 | 0.855 | 0.651 |
| Mule Ring | 10 | 0.167 | 0.100 | 0.220 |

## Live scoring with cached embeddings (8.5)
Embeddings are refreshed from the graph of all transactions before the test period
(2026-08-29) and frozen; each check reads 3 embeddings from an in-memory store (Redis not running) and runs only the head network.

| Measurement | Value |
|---|---|
| Embedding refresh (4487 nodes, 16084 edges), mean of 3 | 2.50 s (graph 1.84 s, GNN 0.64 s, write 0.02 s) |
| Per-check latency, median / p95 / p99 (2000 checks) | 0.26 / 1.17 / 8.02 ms (target < 10 ms) |
| Test payees not in the cache (zero embedding) | 3.6% |
| PR-AUC of live scores on these test checks | 0.727 (embeddings frozen at test start, so no daily refresh) |
