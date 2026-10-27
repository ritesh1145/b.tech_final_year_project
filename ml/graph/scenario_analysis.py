"""
scenario_analysis.py - which graph features fire for which fraud pattern?

Reads  data.raw + data.graph_features (config.yaml)
Writes <out.docs>/scenario_feature_analysis.md  and  <out.images>/scenario_features.png

NOTE: fraud_scenario is used ONLY for this analysis, never as a model feature.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import path  # noqa: E402

d = pd.read_csv(path("data", "raw"))
g = pd.read_csv(path("data", "graph_features"))
m = d.merge(g, on="txn_id")
feats = [c for c in g.columns if c != "txn_id"]

table = m.groupby("fraud_scenario")[feats].mean().round(2)
table.insert(0, "n_rows", m.groupby("fraud_scenario").size())
print(table.T)

# ---- markdown report ----
cols = ["fraud_scenario"] + list(table.columns)
lines = ["# Graph features by scenario (mean value)", "",
         "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
for name, r in table.iterrows():
    lines.append("| " + " | ".join([name] + [str(v) for v in r.values]) + " |")
lines += ["", "Reading: each fraud pattern lights up a different feature, so no single",
          "feature separates fraud from legit; the model must combine them.", ""]
open(f"{path('out', 'docs')}/scenario_feature_analysis.md", "w", encoding="utf-8").write("\n".join(lines))

# ---- chart: 4 key features, one panel each ----
key = ["g_vpa_distinct_payers_24h", "g_device_distinct_users",
       "g_user_txn_count_10min", "g_user_is_new_vpa"]
order = table.sort_index().index
fig, axes = plt.subplots(1, 4, figsize=(18, 5), sharey=True)
for ax, f in zip(axes, key):
    vals = table.loc[order, f]
    colors = ["#c0392b" if not s.startswith("Legit") else "#2e86c1" for s in order]
    ax.barh(order, vals, color=colors)
    ax.set_title(f.replace("g_", ""), fontsize=10)
plt.suptitle("Mean graph feature value per scenario (red = fraud, blue = legit)")
plt.tight_layout()
plt.savefig(f"{path('out', 'images')}/scenario_features.png", dpi=150)
print(f"\nSaved {path('out', 'docs')}/scenario_feature_analysis.md and {path('out', 'images')}/scenario_features.png")
