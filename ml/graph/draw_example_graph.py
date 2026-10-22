"""
draw_example_graph.py - draws a small REAL subgraph from the dataset for the report.

Left: a mule VPA that received money from several victims (mule fan-in).
Right: one fraud device shared by several accounts (shared-device ring).
Writes <out.images>/example_graph.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import path  # noqa: E402

d = pd.read_csv(path("data", "raw"), parse_dates=["timestamp"])
fraud = d[d.is_fraud == 1]

G = nx.DiGraph()

# --- mule fan-in: pick the mule with most distinct fraud payers ---
fan = fraud[fraud.fraud_scenario == "Mule Fan-In"]
mule = fan.groupby("receiver_vpa").user_id.nunique().idxmax()
for r in fan[fan.receiver_vpa == mule].drop_duplicates("user_id").head(5).itertuples():
    G.add_node(r.user_id, kind="user")
    G.add_node(mule, kind="vpa")
    G.add_edge(r.user_id, mule, label=f"Rs{r.amount:,.0f}")

# --- shared-device ring: pick the ring device with most accounts ---
ring = fraud[fraud.fraud_scenario == "Shared-Device Ring"]
dev = ring.groupby("device_id").user_id.nunique().idxmax()
for u in ring[ring.device_id == dev].user_id.unique()[:4]:
    G.add_node(u, kind="user")
    G.add_node(dev, kind="device")
    G.add_edge(u, dev, label="used")

colors = {"user": "#5dade2", "vpa": "#e74c3c", "device": "#58d68d"}
node_colors = [colors[G.nodes[n]["kind"]] for n in G.nodes]
pos = nx.spring_layout(G, seed=7, k=0.9)

plt.figure(figsize=(11, 7))
nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=1500)
nx.draw_networkx_labels(G, pos, font_size=7)
nx.draw_networkx_edges(G, pos, arrows=True, arrowsize=18, node_size=1500)
nx.draw_networkx_edge_labels(G, pos, nx.get_edge_attributes(G, "label"), font_size=7)
plt.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=k)
                    for k, c in colors.items()], loc="lower right")
plt.title("Example fraud subgraphs: mule fan-in (red VPA) and shared-device ring (green)")
plt.axis("off")
plt.tight_layout()
plt.savefig(f"{path('out', 'images')}/example_graph.png", dpi=150)
print(f"mule VPA: {mule} | ring device: {dev}\nSaved {path('out', 'images')}/example_graph.png")
