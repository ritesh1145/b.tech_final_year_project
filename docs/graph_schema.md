# Graph Schema

## Nodes
| Node | Source column | Notes |
|---|---|---|
| User | user_id | account owner |
| VPA | receiver_vpa | payee; null for phishing SMS (no edge) |
| Device | device_id | device that initiated the transaction |

## Edges
| Edge | Attributes |
|---|---|
| User -> VPA (payment) | timestamp, amount, app, txn_id |
| User -> Device (used) | timestamp |

## Temporal leakage rule
For a transaction at time t, only edges with timestamp strictly less than t are visible.
The transaction's own edge and its label are never used. The feature script reads its
state first and updates it afterwards.

## Features (ml/graph/graph_features.py)
| Feature | Meaning | Targets |
|---|---|---|
| g_vpa_distinct_payers_total | distinct users who paid this VPA before | receiver popularity |
| g_vpa_distinct_payers_24h | distinct payers in the last 24 h | mule fan-in |
| g_vpa_txn_count_1h | payments to this VPA in the last hour | sudden bursts at a payee |
| g_vpa_never_seen_before | 1 if no one has paid this VPA before | brand-new payee |
| g_device_distinct_users | accounts seen on this device | shared-device ring |
| g_user_is_new_vpa | 1 if this user never paid this VPA before | new payee for user |
| g_user_txn_count_10min | user's transactions in last 10 min | rapid burst |
| g_user_history_len | user's earlier transactions | thin history |

## Sanity check: mean feature value by class
(paste the table from the terminal here)

## Finding
Total distinct payers is higher for legitimate transactions, because popular merchants
(Swiggy, Zomato) receive payments from hundreds of users. Raw in-degree alone therefore
cannot detect fraud, which is why time-windowed features are used.

## Example subgraphs (from the real dataset)
Drawn by `ml/graph/draw_example_graph.py`; one file per panel as `images/example_graph_<name>.png`.

![example](images/example_graph.png)

v3 (`v3/images/example_graph.png`) adds a third panel: victims pay a mule VPA and the account that owns it forwards
the money on to other VPAs (Mule Ring + Mule Forwarding), which is the multi-hop path the user-owns-VPA edge exposes.

![example v3](v3/images/example_graph.png)

## Feature behaviour per fraud scenario
![scenario features](images/scenario_features.png)

Full table: [scenario_feature_analysis.md](scenario_feature_analysis.md)

### Findings
- Rapid Burst is caught by g_user_txn_count_10min (2.58 vs 0.01).
- Shared-Device Ring is caught by g_device_distinct_users (3.36 vs about 1.08).
- Mule Fan-In shows up in g_vpa_distinct_payers_24h (4.22) and g_vpa_txn_count_1h (1.25).
- Phishing rows have no payee VPA, so graph features carry almost no signal; the text model must catch them.
- Stealth Fraud is the hardest case: only g_user_is_new_vpa fires (0.97), and legitimate "New P2P" payments score 0.99 on the same feature.