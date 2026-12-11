"""
draw_example_graph.py - draws small REAL subgraphs from the dataset for the report.

  mule fan-in         the mule VPA with the most distinct fraud payers, and up to 5 of its victims
  shared-device ring  the fraud device used by the most accounts, and up to 4 of those accounts
  mule chain          (only if the data has Mule Ring + Mule Forwarding, i.e. v3) victims pay a mule VPA, the account
                      that owns that VPA forwards the money on to other VPAs; the mule with the most onward VPAs
Each panel is saved on its own (example_graph_<name>.png) and all panels together (example_graph.png).

Run:  python ml/graph/draw_example_graph.py        (UPI_CONFIG=config_v3.yaml for v3)
Out:  <out.images>/example_graph.png, example_graph_fan_in.png, example_graph_device_ring.png[, example_graph_chain.png]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import path  # noqa: E402

COLORS = {"victim": "#5dade2", "account": "#85c1e9", "mule VPA": "#e74c3c", "mule account": "#f5b041", "device": "#58d68d",
          "onward VPA": "#af7ac5"}


def rs(x):
    return f"Rs {x:,.0f}"


def fan_in(fraud):
    fan = fraud[fraud.fraud_scenario == "Mule Fan-In"]
    if fan.empty:
        return None
    mule = fan.groupby("receiver_vpa").user_id.nunique().idxmax()
    G = nx.DiGraph()
    G.add_node(mule, kind="mule VPA")
    for r in fan[fan.receiver_vpa == mule].drop_duplicates("user_id").head(5).itertuples():
        G.add_node(r.user_id, kind="victim")
        G.add_edge(r.user_id, mule, label=rs(r.amount))
    return G, f"Mule fan-in: {G.in_degree(mule)} victims pay one VPA", nx.shell_layout(G, [[mule], [n for n in G if n != mule]])


def device_ring(fraud):
    ring = fraud[fraud.fraud_scenario == "Shared-Device Ring"]
    if ring.empty:
        return None
    dev = ring.groupby("device_id").user_id.nunique().idxmax()
    G = nx.DiGraph()
    G.add_node(dev, kind="device")
    for u in ring[ring.device_id == dev].user_id.unique()[:4]:
        G.add_node(u, kind="account")
        G.add_edge(u, dev, label="logs in")
    return G, f"Shared-device ring: {G.in_degree(dev)} accounts on one device", nx.shell_layout(G, [[dev], [n for n in G if n != dev]])


def chain(d, fraud):
    fw = fraud[fraud.fraud_scenario == "Mule Forwarding"]
    if fw.empty or not (fraud.fraud_scenario == "Mule Ring").any():
        return None
    owners = fw.groupby("user_id").agg(vpa=("user_vpa", "first"), out=("receiver_vpa", "nunique"))
    inflow = fraud[fraud.fraud_scenario == "Mule Ring"].groupby("receiver_vpa").user_id.nunique()
    owners["victims"] = owners.vpa.map(inflow).fillna(0)
    owners = owners[owners.victims > 0]
    if owners.empty:
        return None
    mule = (owners.out * 10 + owners.victims).idxmax()
    vpa = owners.loc[mule, "vpa"]
    G = nx.DiGraph()
    G.add_node(vpa, kind="mule VPA")
    G.add_node(mule, kind="mule account")
    G.add_edge(vpa, mule, label="owned by")
    victims = fraud[(fraud.fraud_scenario == "Mule Ring") & (fraud.receiver_vpa == vpa)].drop_duplicates("user_id").head(4)
    for r in victims.itertuples():
        G.add_node(r.user_id, kind="victim")
        G.add_edge(r.user_id, vpa, label=rs(r.amount))
    onward = fw[fw.user_id == mule].groupby("receiver_vpa").amount.sum().sort_values(ascending=False).head(3)
    for v, amt in onward.items():
        G.add_node(v, kind="onward VPA")
        G.add_edge(mule, v, label=f"{rs(amt)} total")
    pos = {}
    for i, n in enumerate(victims.user_id):
        pos[n] = (0, -i + (len(victims) - 1) / 2)
    pos[vpa], pos[mule] = (1, 0), (2, 0)
    for i, n in enumerate(onward.index):
        pos[n] = (3, -i + (len(onward) - 1) / 2)
    return G, "Mule chain: victims pay a mule VPA, its owner forwards the money", pos


def draw(ax, G, title, pos):
    kinds = [G.nodes[n]["kind"] for n in G]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=[COLORS[k] for k in kinds], node_size=700,
                           edgecolors="#333333", linewidths=0.8)
    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True, arrowsize=14, node_size=700, edge_color="#555555")
    nx.draw_networkx_edge_labels(G, pos, nx.get_edge_attributes(G, "label"), ax=ax, font_size=7, label_pos=0.45,
                                 bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"})
    span = max(p[1] for p in pos.values()) - min(p[1] for p in pos.values()) or 1.0
    for n, (x, y) in pos.items():   # names under the nodes, so long VPAs stay readable
        ax.text(x, y - 0.09 * span, n, ha="center", va="top", fontsize=7.5)
    present = [k for k in COLORS if k in kinds]
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=COLORS[k], markersize=9, label=k) for k in present],
              loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=len(present), frameon=False, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.margins(0.18)
    ax.axis("off")


def main():
    d = pd.read_csv(path("data", "raw"), parse_dates=["timestamp"])
    fraud = d[d.is_fraud == 1]
    panels = {"fan_in": fan_in(fraud), "device_ring": device_ring(fraud), "chain": chain(d, fraud)}
    panels = {k: v for k, v in panels.items() if v is not None}
    out = path("out", "images")
    for name, (G, title, pos) in panels.items():
        fig, ax = plt.subplots(figsize=(7, 5))
        draw(ax, G, title, pos)
        fig.tight_layout()
        fig.savefig(f"{out}/example_graph_{name}.png", dpi=150)
        plt.close(fig)
        print(f"{name}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges -> {out}/example_graph_{name}.png")
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 5.2))
    for ax, (G, title, pos) in zip(axes, panels.values()):
        draw(ax, G, title, pos)
    fig.tight_layout()
    fig.savefig(f"{out}/example_graph.png", dpi=150)
    print(f"Saved {out}/example_graph.png")


if __name__ == "__main__":
    main()
