# GraphSAGE edge explanations: quality per fraud scenario

Script: `ml/graph/explanation_quality.py` | data: `data/raw/upi_v2.csv` | model `graphsage.pt` (seed
42) | fraud transactions of the test days, up to 40 per scenario, explained with
`edge_importance.py` (gradient saliency on edge masks). Definitions at the top of the script.

| scenario | n | flagged by GraphSAGE | median edges | hit@5 (fraud links in top 5) | base rate (all edges) | abs. prob change, top-5 removed | abs. prob change, 5 random removed | signed change, top-5 removed |
|---|---|---|---|---|---|---|---|---|
| Mule Fan-In | 40 | 0.53 | 2313 | 0.55 | 0.06 | 0.255 | 0.001 | +0.255 |
| Phishing | 39 | 0.87 | 1359 | 0.25 | 0.03 | 0.084 | 0.000 | +0.084 |
| Probe Then Drain | 26 | 0.58 | 2088 | 0.48 | 0.05 | 0.282 | 0.001 | +0.282 |
| Rapid Burst | 36 | 0.75 | 2104 | 0.57 | 0.06 | 0.209 | 0.000 | +0.209 |
| Shared-Device Ring | 17 | 1.00 | 2659 | 0.81 | 0.08 | 0.004 | 0.000 | +0.004 |
| Stealth Fraud | 39 | 0.54 | 2364 | 0.57 | 0.06 | 0.279 | 0.001 | +0.279 |
| **all** | 197 | 0.69 | 2104 | 0.51 | 0.05 | 0.200 | 0.000 | +0.200 |

hit@5 above the base rate = the explanation points at earlier fraud links more often than a random edge would.
Fidelity: removing the top-5 edges changes the probability by 0.200 on average vs 0.000 for 5
random edges (410x), so the named edges are the ones the score depends on. The signed column shows the
direction: a negative value means the score falls without those edges, a positive one that the edges were holding it
down. Scenarios with very small graphs (few edges, base rate near 1) make hit@5 uninformative.
