"""
experiment_f.py - Experiment F: does GraphSAGE edge importance point at the real mule ring?

For every fraud transaction in the test period that belongs to a mule network (scenario_id RING..),
rank the nodes of its 2-hop computation graph (minus the transaction's own user, payee and
device) by the importance of their strongest edge (edge_importance.py), and measure
precision@k = share of the top-k nodes that are members of the same ring event.

Ground truth (dataset v3, scenario_id - used only here, never as a feature):
  ring members (strict) = the ring's own accounts: every payee of the event, and the user, own VPA
                          and device of every forwarding row
  event members (broad) = strict + the other victims (users) and their devices
Baseline: a random ranking of the same candidate nodes (expected precision = member share).

Run:  UPI_CONFIG=config_v3.yaml python ml/graph/experiment_f.py
Out:  "## Experiment F" section in <out.docs>/results_gnn.md
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edge_importance import context, explain  # noqa: E402
from live_score import upsert_section  # noqa: E402
from config import path, split_masks  # noqa: E402

KS = [3, 5, 10]


def members(rows):
    strict = set(rows.receiver_vpa.dropna())
    fw = rows[rows.fraud_scenario == "Mule Forwarding"]
    strict |= set(fw.user_id) | set(fw.user_vpa) | set(fw.device_id)
    broad = strict | set(rows.user_id) | set(rows.device_id)
    return strict, broad


def main():
    df = context()[0]
    if "scenario_id" not in df:
        sys.exit("Experiment F needs scenario_id (dataset v3): run with UPI_CONFIG=config_v3.yaml")
    test = split_masks(df.timestamp)[2].values
    target = df[test & (df.is_fraud == 1) & df.scenario_id.str.startswith("RING")]
    groups = {sid: members(g) for sid, g in df[df.scenario_id.str.startswith("RING")].groupby("scenario_id")}

    res = []
    for r in target.itertuples():
        ex = explain(r.txn_id)
        names, own = ex["names"], set(ex["centres"])
        best = {}
        for i, j, s in ex["edges"]:
            for n in (i, j):
                if n not in own:
                    best[n] = max(best.get(n, 0.0), s)
        if not best:
            continue
        cand = sorted(best, key=lambda n: -best[n])
        strict, broad = groups[r.scenario_id]
        rec = dict(txn_id=r.txn_id, scenario=r.fraud_scenario, n_cand=len(cand), prob=ex["prob"])
        for name, ms in (("strict", strict), ("broad", broad)):
            hit = np.array([names[n] in ms for n in cand])
            rec[f"{name}_base"] = hit.mean()
            for k in KS:
                rec[f"{name}_p@{k}"] = hit[:k].mean()
        res.append(rec)
    res = pd.DataFrame(res)
    print(f"{len(target)} ring transactions in the test period, {len(res)} with a non-empty graph neighbourhood")

    lines = ["| Ground truth | " + " | ".join(f"precision@{k}" for k in KS) + " | random ranking |",
             "|---|" + "---|" * (len(KS) + 1)]
    for name, label in (("strict", "ring accounts (strict)"), ("broad", "ring event incl. other victims (broad)")):
        cells = [f"{res[f'{name}_p@{k}'].mean():.3f}" for k in KS]
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {res[f'{name}_base'].mean():.3f} |")
    by_scen = res.groupby("scenario")[[f"strict_p@{k}" for k in KS]].mean().round(3)
    by_scen.insert(0, "n", res.groupby("scenario").size())
    scen_md = ["| scenario | n | " + " | ".join(f"strict p@{k}" for k in KS) + " |", "|---|---|" + "---|" * len(KS)]
    scen_md += [f"| {s} | {int(v.n)} | " + " | ".join(f"{v[f'strict_p@{k}']:.3f}" for k in KS) + " |"
                for s, v in by_scen.iterrows()]
    body = f"""Test-period fraud transactions of the mule rings (scenario_id RING..): {len(res)} of {len(target)}
have at least one neighbour in their 2-hop snapshot graph (median {int(res.n_cand.median())} candidate nodes).
Candidates are ranked by GraphSAGE edge importance (gradient saliency); the snapshot holds only
edges from earlier days, so same-day forwards are never visible.

{chr(10).join(lines)}

By row type (strict ground truth):
{chr(10).join(scen_md)}
"""
    print(body)
    upsert_section(f"{path('out', 'docs')}/results_gnn.md", "Experiment F - edge importance vs true mule rings", body)
    res.to_csv(f"{path('out', 'docs')}/results_experiment_f.csv", index=False)


if __name__ == "__main__":
    main()
