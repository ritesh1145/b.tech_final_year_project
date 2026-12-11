# Paper sections: transaction graph, GraphSAGE, fusion, retraining

Draft text for the paper. Every number is copied from a results file in `docs/` (v2, 15,000 rows, 90 days) or
`docs/v3/` (v3, 30,000 rows, 180 days); the source is named after each table or paragraph. Unless stated otherwise,
results are mean ± std over five seeds (42-46) on a time-based split (v2: train days 0-59, validation 60-74, test
75-89; v3: 0-119 / 120-149 / 150-179), and every threshold or weight is chosen on the validation days only.

---

**Figure: system architecture** (`images/architecture.png`): the phone app or dashboard calls the FastAPI backend,
which reads the Redis feature store, scores XGBoost and the live GraphSAGE score, fuses them, explains the result
with SHAP, assigns a fraud type and advice, stores the check and pushes alerts; the retraining loop learns from the
stored labels.

## 1. Transaction graph

Each transaction connects three kinds of node: the paying **user**, the payee **VPA** and the **device** that
initiated it. A payment adds a user–VPA edge and every transaction adds a user–device edge. In v3 each account also
has its own VPA, and a user–own-VPA ("owns") edge links the two, so money that a payee receives and then forwards
appears as a multi-hop path (victim → mule VPA → mule account → onward VPA). The graph carries no labels.

**Temporal rule.** A transaction on day *d* is scored on a snapshot that contains only edges from days < *d*. Its own
edge, all same-day edges and every label are invisible, during training and when serving. Node features are
computed from that snapshot only: node type (one-hot), log degree, log number of distinct neighbours, mean log amount
of the node's edges and share of night-time (00:00-06:00) edges.

**Example subgraphs** (`images/example_graph.png`, `v3/images/example_graph.png`, drawn from the data by
`ml/graph/draw_example_graph.py`): (a) mule fan-in, five victims paying one VPA; (b) shared-device ring, four
accounts on one device; (c) v3 only, a mule chain in which four victims pay a mule VPA whose owner forwards the money
to three other VPAs.

## 2. GraphSAGE classifier

**Model.** Two GraphSAGE (SAGEConv, mean aggregation) layers of width 64 embed every node of the day's snapshot.
For a transaction, the embeddings of its user, payee and device are concatenated with three transaction attributes
(log amount, night flag, no-payee flag) and passed to a two-layer head (64 units, ReLU, dropout 0.2) that outputs the
fraud logit. Training uses weighted binary cross-entropy (positive weight = legit/fraud ratio of the training days),
Adam (learning rate 0.005, weight decay 1e-5), one snapshot per training day in random order, up to 40 epochs and
early stopping on validation PR-AUC (patience 6). A node unseen in the snapshot gets the default embedding of its
node type. Code: `ml/graph/train_graphsage.py`.

**Experiment C - GraphSAGE alone** (`results_gnn.md`, `v3/results_gnn.md`):

| data | model | PR-AUC | ROC-AUC | precision | recall | F1 |
|---|---|---|---|---|---|---|
| v2 | GraphSAGE (graph + amount/time) | 0.873 ± 0.021 | 0.981 ± 0.005 | 0.852 ± 0.066 | 0.688 ± 0.049 | 0.758 ± 0.030 |
| v2 | GraphSAGE (graph structure only) | 0.746 ± 0.010 | 0.962 ± 0.004 | 0.794 ± 0.008 | 0.497 ± 0.031 | 0.611 ± 0.026 |
| v3 | GraphSAGE (graph + amount/time) | 0.688 ± 0.012 | 0.868 ± 0.003 | 0.773 ± 0.019 | 0.624 ± 0.014 | 0.690 ± 0.008 |
| v3 | GraphSAGE (graph structure only) | 0.624 ± 0.016 | 0.859 ± 0.003 | 0.676 ± 0.039 | 0.573 ± 0.022 | 0.619 ± 0.018 |

Graph structure alone already separates fraud well above the base rate; the three transaction attributes add
0.127 (v2) and 0.064 (v3) PR-AUC.

**Recall by scenario** (v3, seed 42, test days, `v3/results_gnn.md`). The structural scenarios are where the graph is
strongest: Mule Fan-In 1.0 (62 test frauds), Mule Forwarding 1.0 (21), Shared-Device Ring 1.0 (48), Phishing 0.952
(42), Fake Payment Proof 0.857 (14). It is weakest where the fraud leaves little structure: Investment Scam 0.2 (5),
QR Swap 0.25 (8), Rapid Burst 0.406 (32) and Mule Ring 0.5 (10). Rows labelled fraud whose scenario is "Legit ..." are
the generator's flipped labels (label noise) and are recalled at 0.0 in almost every case, as they should be.

**Tuning** (`v3/results_gnn_tuning.md`). One factor at a time was varied from the settings above (hidden size 32 /
64 / 128, 1-3 layers, all neighbours or at most 10 / 25 per node, learning rate 0.002 / 0.005 / 0.01), with the first
two seeds, and chosen on validation PR-AUC. The best setting, at most 10 neighbours per node, reached 0.631 ± 0.013 against
0.627 ± 0.021 for the current settings; a gain of 0.005 is far below the seed-to-seed spread (0.021), so under the same
"gain > 1 std" rule used for retraining the current settings stay. Capping neighbours mainly makes training faster.

## 3. Explaining a graph score

The API explains a GraphSAGE score with gradient saliency on edge masks (`ml/graph/edge_importance.py`): every edge
of the transaction's computation graph gets a mask weight inside every SAGEConv layer, and an edge's importance is
|∂ logit / ∂ mask|. The importance is shown on the edges of the dashboard's graph
view. It is not computed inside a check: the graph view asks `GET /api/graph-importance/{txn_id}` when the analyst
opens it (first request for a transaction p95 322 ms, repeated requests p95 2.0 ms from a 256-entry cache;
`results_latency.md`, 11 Dec 2026), so `/api/analyze-txn` stays at a client p95 of 26.1 ms. The importance values
are the same as when they were computed inline (`v3/results_importance_parity.md`). The gradient pass runs in one
dedicated thread; run in the web server's request threads it made memory grow with every request.

**Quality** (`v3/results_explanation_quality.md`, `results_explanation_quality.md`), on up to 40 test-day fraud
transactions per scenario. *hit@5* is the share of the top-5 edges that are earlier fraud links (an earlier
transaction on the same user–payee, user–device or user–own-VPA pair was fraud); the *base rate* is the same share
over all edges of the computation graph. *Fidelity* is the absolute change of the GraphSAGE probability when the
top-5 edges are removed, against 5 random edges (5 draws).

| data | transactions | hit@5 | base rate | abs. change, top-5 removed | abs. change, 5 random removed |
|---|---|---|---|---|---|
| v2 | 197 | 0.51 | 0.05 | 0.200 | 0.000 |
| v3 | 240 | 0.57 | 0.09 | 0.119 | 0.002 |

The explanations point at earlier fraud links far more often than a random edge would (v3: 0.80 for Shared-Device
Ring and Investment Scam, 0.66 for Mule Ring, against a base rate of 0.05), and the named edges are the ones the score
depends on: removing them moves the probability 72x (v3) and 410x (v2) more than removing random edges. The sign is
not what one might expect, however: removing the top-5 edges *raises* the probability on average (+0.075 on v3,
+0.200 on v2; in v3 only Mule Forwarding, -0.065, and Shared-Device Ring, -0.049, fall). Saliency measures how much an
edge matters, not in which direction it pushes, so the explanation should be read as "these connections decide the
score", not "these connections make it fraud". A signed attribution method is future work.

**Experiment F - does the explanation find the real mule ring?** (`v3/results_gnn.md`, run 11 Dec 2026). For each
fraud transaction of a v3 mule-ring event, the nodes of its computation graph (other than its own user, payee and
device) are ranked by the importance of their strongest edge, and precision@k is the share of the top-k nodes that
belong to the same ring. "Strict" counts only the ring's own accounts (its payees and the accounts, own VPAs and
devices that forward the money); "broad" also counts the event's other victims. The ring labels come from the
generator and are used only here. Mean ± std over five GraphSAGE seeds (seed 42 = the deployed model, test PR-AUC
0.686; seeds 43-46 trained with the same settings, 0.669-0.708):

| transactions | ground truth | precision@3 | precision@5 | precision@10 | random ranking |
|---|---|---|---|---|---|
| test days (21) | strict | 0.683 ± 0.080 | 0.594 ± 0.045 | 0.456 ± 0.016 | 0.342 |
| test days (21) | broad | 0.794 ± 0.020 | 0.789 ± 0.017 | 0.734 ± 0.019 | 0.529 |
| validation + test days (46) | strict | 0.575 ± 0.053 | 0.497 ± 0.034 | 0.395 ± 0.016 | 0.304 |
| validation + test days (46) | broad | 0.667 ± 0.009 | 0.655 ± 0.018 | 0.595 ± 0.013 | 0.440 |

On the test days two of the three most important neighbours are ring accounts (0.683 against 0.342 for a random
ranking). The result depends on the row type: for the forwarding rows, whose graph is small, precision@3 is
1.000 ± 0.000; for the victims' payments into the ring (Mule Ring, 10 test rows) it is 0.333 ± 0.169, because the
payee's computation graph holds hundreds of earlier, unrelated payers. Same-day forwards are not visible in the
snapshot (days < d), which caps what any explanation can find.

**Example** (`images/evidence_importance.png`): a test-period mule fan-in payment with GraphSAGE probability 1.00.
The six earlier payers of the payee carry the largest importances (0.26-0.29), the user's usual merchants almost
none (0.01-0.04).

## 4. Fusing GraphSAGE with XGBoost

**Fusion.** The fused score is s = w · p_XGB + (1 − w) · p_GNN with w ∈ {0, 0.1, …, 1} chosen by validation PR-AUC
(`ml/fusion.py`). For the API (`ml/fusion_live.py`) the fused score is then calibrated with isotonic regression on the
validation days and banded with the same rule as XGBoost alone (High at validation precision 0.8; Medium at
validation recall 0.9 within a 10% alert budget), so the two are compared on equal terms.

**Experiment D - fusion ablation** (`results_fusion.md`, `v3/results_fusion.md`; A = transaction/SMS features, B = user history,
C = hand-crafted graph features):

| data | model | PR-AUC | recall | w |
|---|---|---|---|---|
| v2 | XGBoost A+B | 0.975 ± 0.000 | 0.942 ± 0.006 | - |
| v2 | XGBoost A+B + GraphSAGE | 0.986 ± 0.001 | 0.959 ± 0.010 | 0.64 |
| v2 | XGBoost A+B+C | 0.993 ± 0.000 | 0.953 ± 0.005 | - |
| v2 | XGBoost A+B+C + GraphSAGE | 0.993 ± 0.000 | 0.953 ± 0.005 | 1.00 |
| v3 | XGBoost A+B | 0.702 ± 0.001 | 0.571 ± 0.008 | - |
| v3 | XGBoost A+B + GraphSAGE | 0.753 ± 0.003 | 0.659 ± 0.006 | 0.48 |
| v3 | XGBoost A+B+C | 0.753 ± 0.001 | 0.668 ± 0.018 | - |
| v3 | XGBoost A+B+C + GraphSAGE | 0.763 ± 0.001 | 0.680 ± 0.006 | 0.80 |

Without hand-crafted graph features, GraphSAGE adds 0.011 (v2) and 0.051 (v3) PR-AUC; on v3 it alone recovers the
whole gain of the hand-crafted graph features (0.753 either way). With them, it adds nothing on the easier v2 data
(validation picks w = 1, i.e. XGBoost alone) and 0.010 PR-AUC on v3.

**Live in the API** (`results_live_graph.md`, `v3/results_live_graph.md`). `/api/precheck` (before a payment, no SMS)
and `/api/analyze-txn` (full context) score the GraphSAGE probability from cached per-day embeddings and fuse it with
XGBoost. Test days, mean ± std over seeds:

| data | endpoint | model | PR-AUC | precision High | recall High | alert rate (≥ Medium) | w |
|---|---|---|---|---|---|---|---|
| v2 | precheck | XGBoost alone | 0.970 ± 0.008 | 0.819 ± 0.016 | 0.981 ± 0.004 | 0.094 ± 0.002 | |
| v2 | precheck | fused | 0.971 ± 0.008 | 0.816 ± 0.011 | 0.983 ± 0.002 | 0.095 ± 0.001 | 1.0, 1.0, 1.0, 0.9, 1.0 |
| v3 | precheck | XGBoost alone | 0.709 ± 0.003 | 0.813 ± 0.034 | 0.659 ± 0.009 | 0.102 ± 0.006 | |
| v3 | precheck | fused | 0.722 ± 0.005 | 0.834 ± 0.017 | 0.676 ± 0.005 | 0.080 ± 0.010 | 0.7, 0.7, 0.8, 0.8, 0.7 |
| v3 | analyze-txn | XGBoost alone | 0.733 ± 0.003 | 0.804 ± 0.024 | 0.697 ± 0.005 | 0.100 ± 0.005 | |
| v3 | analyze-txn | fused | 0.748 ± 0.002 | 0.866 ± 0.032 | 0.694 ± 0.015 | 0.098 ± 0.010 | 0.8 × 5 |

On v3 the fused pre-payment check finds more fraud at High (recall 0.659 → 0.676) while raising fewer alerts
(0.102 → 0.080); Medium recall drops slightly (0.715 → 0.708). The full-context check gains precision at High
(0.804 → 0.866) at equal recall. On v2 validation keeps XGBoost alone (deployed w = 1.0), so the live graph changes
nothing there.

**End-to-end check** (`results_precheck_check.md`, `v3/results_precheck_check.md`). Every test-day payment was sent
through the real `POST /api/precheck` endpoint in time order. All 2,390 (v2) and 4,496 (v3) checks were scored with
the fused score, with no fallback to XGBoost alone; the live GraphSAGE probability matched the offline one to within
1.19e-07, and the API risk score matched the offline model exactly. Server-side latency per check, including features,
both models, SHAP and storage: p95 24.9 ms (v2) and 32.8 ms (v3), p99 33.4 / 53.1 ms, well under the 200 ms target.
Dashboard replays of past days use the fused score too: the
embeddings of every test-period day are prepared in the background at start-up and kept in the cache (300 of 300
replays spread over the 30 test days fused, `results_latency.md`; `v3/results_replay_fusion.md`: 76 of 300 replays fused with the old 8-day cache, 300 of 300 now, for 34.6 MB of
embeddings and 13.1 s of background preparation after start-up; live "now" scores are unchanged). If torch or the model is missing, the day's embeddings are not ready, or the graph score exceeds its time budget, the
check falls back to XGBoost alone and `/api/health` reports why.

**Experiment E - ranking a review list** (`results_precision_at_k.md`, `v3/results_precision_at_k.md`). Precision of the top-k test
transactions, v3:

| check | model | P@10 | P@50 | P@100 | P@500 |
|---|---|---|---|---|---|
| full | best possible | 1.000 | 1.000 | 1.000 | 0.746 |
| full | XGBoost | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.980 ± 0.006 | 0.555 ± 0.004 |
| full | GraphSAGE | 0.900 ± 0.000 | 0.976 ± 0.008 | 0.976 ± 0.005 | 0.521 ± 0.012 |
| full | fused | 1.000 ± 0.000 | 0.980 ± 0.000 | 0.990 ± 0.000 | 0.561 ± 0.004 |
| pre-payment | best possible | 1.000 | 1.000 | 1.000 | 0.646 |
| pre-payment | XGBoost | 1.000 ± 0.000 | 0.980 ± 0.000 | 0.982 ± 0.004 | 0.466 ± 0.004 |
| pre-payment | GraphSAGE | 0.980 ± 0.040 | 0.988 ± 0.010 | 0.952 ± 0.022 | 0.445 ± 0.010 |
| pre-payment | fused | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.476 ± 0.003 |

A reviewer working down the top 100 pre-payment alerts would find only fraud with the fused score. At k = 500 all
models stay well below the best possible (0.746 / 0.646), which is where the remaining, structure-poor fraud sits.

## 5. Drift monitoring and retraining

**Drift.** `ml/drift.py` compares recent checks with a reference (the 30 validation days of the live model) using the
population stability index per feature and for the score, on deciles of the reference: < 0.10 stable, 0.10-0.25
warning, ≥ 0.25 drift. Features that grow with time by design (history length, distinct payees of a user, all-time
payers of a VPA) are reported but never trigger. The API exposes the report at `GET /api/drift`.

**Retraining loop** (`ml/retrain.py`). A candidate is trained on a rolling window of the last 150 labelled days
(stored labels plus user feedback: a confirmed fraud or not-fraud report counts fully, a "reported" or "paid anyway"
action counts half) and validated on the 30 days after it. It runs in shadow next to the live model and is promoted
only if its validation PR-AUC gain is larger than one standard deviation (paired bootstrap, 200 resamples) and its
share of last week's payments at Medium or above stays within the 10% alert budget. The previous model is archived,
and `--rollback` restores it.

**Experiment H** (`v3/results_retrain.md`). A longer run of the v3 generator (41,048 payments, 271 days): the first
model is trained on days 0-149 and calibrated on 150-179, then 13 weeks of payments arrive in time order.

| strategy | PR-AUC, all weeks | recall High, all weeks | share ≥ Medium | PR-AUC, last 4 weeks | retrains | promotions |
|---|---|---|---|---|---|---|
| never | 0.662 ± 0.003 | 0.602 ± 0.014 | 0.074 ± 0.011 | 0.691 ± 0.005 | 0 | 0 |
| weekly | 0.661 ± 0.003 | 0.606 ± 0.006 | 0.080 ± 0.007 | 0.688 ± 0.006 | 13 | 2.0 ± 0.9 |
| on drift | 0.662 ± 0.003 | 0.602 ± 0.014 | 0.074 ± 0.011 | 0.691 ± 0.005 | 0 | 0 |

Weekly curves: `images/retrain_weekly.png`. The generated stream does not drift: over all seeds the first model's weeks were 60 times "stable" and 5 times
"warning", never "drift", and the largest score PSI was 0.055. Drift-triggered retraining therefore never fired, and
weekly retraining gained nothing (PR-AUC 0.661 vs 0.662): the gate blocked 55 candidates for too small a PR-AUC gain
and 10 for exceeding the alert budget. After the promotions of weeks 8 and 9, the weekly strategy's share of payments at Medium or
above rose to 0.102 and 0.103 in weeks 10 and 12, just over the 10% budget: the gate checks the budget on the last
week before promoting, not on the weeks after. The loop behaves as intended, refusing changes that are not clearly better,
but the experiment cannot show a benefit of retraining because the synthetic data is stationary. A stream with
injected concept drift (new mule patterns appearing mid-stream) is needed to test that.

## 6. Limitations

- All results are on synthetic data from our own generators; v3 adds label noise and harder, structure-poor scenarios,
  and every number above drops from v2 to v3.
- The live graph is rebuilt once per day (snapshot of days < d), so it cannot see a mule pattern that forms within
  the same day; the tabular minute/hour graph features cover that window.
- Edge explanations are unsigned (section 3).
- Experiment H uses a stationary stream; it tests the mechanics of the loop, not its value under real drift.
