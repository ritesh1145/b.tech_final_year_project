# GraphSAGE edge explanations: quality per fraud scenario

Script: `ml/graph/explanation_quality.py` | data: `data/raw/upi_v3.csv` | model `graphsage.pt` (seed
42) | fraud transactions of the test days, up to 40 per scenario, explained with
`edge_importance.py` (gradient saliency on edge masks). Definitions at the top of the script.

| scenario | n | flagged by GraphSAGE | median edges | hit@5 (fraud links in top 5) | base rate (all edges) | abs. prob change, top-5 removed | abs. prob change, 5 random removed | signed change, top-5 removed |
|---|---|---|---|---|---|---|---|---|
| Fake Payment Proof | 14 | 0.86 | 4886 | 0.54 | 0.05 | 0.102 | 0.000 | +0.013 |
| Investment Scam | 5 | 0.20 | 5336 | 0.80 | 0.05 | 0.231 | 0.000 | +0.231 |
| Mule Fan-In | 40 | 1.00 | 3479 | 0.52 | 0.05 | 0.079 | 0.001 | +0.074 |
| Mule Forwarding | 11 | 1.00 | 11 | 1.00 | 1.00 | 0.082 | 0.032 | -0.065 |
| Mule Ring | 10 | 0.50 | 4370 | 0.66 | 0.05 | 0.289 | 0.000 | +0.289 |
| Phishing | 40 | 0.95 | 2550 | 0.42 | 0.05 | 0.028 | 0.000 | +0.023 |
| Probe Then Drain | 18 | 0.61 | 3752 | 0.58 | 0.05 | 0.227 | 0.000 | +0.206 |
| QR Swap | 8 | 0.25 | 4758 | 0.62 | 0.05 | 0.193 | 0.000 | +0.165 |
| Rapid Burst | 32 | 0.41 | 4259 | 0.36 | 0.05 | 0.170 | 0.000 | +0.140 |
| Shared-Device Ring | 40 | 1.00 | 4946 | 0.80 | 0.05 | 0.070 | 0.000 | -0.049 |
| Stealth Fraud | 22 | 0.64 | 3207 | 0.48 | 0.05 | 0.183 | 0.000 | +0.140 |
| **all** | 240 | 0.78 | 3738 | 0.57 | 0.09 | 0.119 | 0.002 | +0.075 |

hit@5 above the base rate = the explanation points at earlier fraud links more often than a random edge would.
Fidelity: removing the top-5 edges changes the probability by 0.119 on average vs 0.002 for 5
random edges (72x), so the named edges are the ones the score depends on. The signed column shows the
direction: a negative value means the score falls without those edges, a positive one that the edges were holding it
down. Scenarios with very small graphs (few edges, base rate near 1) make hit@5 uninformative.
