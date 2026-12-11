"""
experiment_f.py - Experiment F: does GraphSAGE edge importance point at the real mule ring?

For every fraud transaction that belongs to a mule network (scenario_id RING..), rank the nodes of its 2-hop
computation graph (minus the transaction's own user, payee and device) by the importance of their strongest edge
(edge_importance.py), and measure precision@k = share of the top-k nodes that are members of the same ring event.

Ground truth (dataset v3, scenario_id - used only here, never as a feature):
  ring members (strict) = the ring's own accounts: every payee of the event, and the user, own VPA
                          and device of every forwarding row
  event members (broad) = strict + the other victims (users) and their devices
Baseline: a random ranking of the same candidate nodes (expected precision = member share).

Seeds: the first seed uses the deployed model (graphsage.pt, the one the API explains). Only that model is saved, so
the other seeds are trained here with the deployed settings and the protocol of train_graphsage.py; their test
PR-AUC is printed next to the deployed one. (Training is deterministic on one machine, but not bit-identical
across machines, so a model retrained here is not the one saved by another machine's run.)
Transactions: the test days (as before) and, for more transactions, also the validation days (the model never
trains on them; they only pick its epoch and threshold).

Run:  UPI_CONFIG=config_v3.yaml python ml/graph/experiment_f.py
Out:  "## Experiment F" section in <out.docs>/results_gnn.md, <out.docs>/results_experiment_f.csv (one row per
      transaction and seed)
"""
import datetime
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edge_importance import context, explain  # noqa: E402
from live_score import upsert_section  # noqa: E402
from train_graphsage import day_tensors, gnn_params, run, snapshot  # noqa: E402
from config import load_config, path, split_days  # noqa: E402

KS = [3, 5, 10]


def members(rows):
    strict = set(rows.receiver_vpa.dropna())
    fw = rows[rows.fraud_scenario == "Mule Forwarding"]
    strict |= set(fw.user_id) | set(fw.user_vpa) | set(fw.device_id)
    broad = strict | set(rows.user_id) | set(rows.device_id)
    return strict, broad


def score_txn(r, model, groups):
    ex = explain(r.txn_id, model)
    names, own = ex["names"], set(ex["centres"])
    best = {}
    for i, j, s in ex["edges"]:
        for n in (i, j):
            if n not in own:
                best[n] = max(best.get(n, 0.0), s)
    if not best:
        return None
    cand = sorted(best, key=lambda n: -best[n])
    strict, broad = groups[r.scenario_id]
    rec = dict(txn_id=r.txn_id, scenario=r.fraud_scenario, n_cand=len(cand), prob=ex["prob"])
    for name, ms in (("strict", strict), ("broad", broad)):
        hit = np.array([names[n] in ms for n in cand])
        rec[f"{name}_base"] = hit.mean()
        for k in KS:
            rec[f"{name}_p@{k}"] = hit[:k].mean()
    return rec


def ms(x):
    return f"{np.mean(x):.3f} ± {np.std(x):.3f}"


def main(epochs=40):
    t0 = time.time()
    df, n_nodes, sizes, *_ = context()
    if "scenario_id" not in df:
        sys.exit("Experiment F needs scenario_id (dataset v3): run with UPI_CONFIG=config_v3.yaml")
    seeds = load_config()["seeds"]
    tr_end, va_end, n_days = split_days(df.timestamp)
    ring = df.scenario_id.fillna("").str.startswith("RING")
    target = df[ring & (df.is_fraud == 1) & (df.day >= tr_end)]
    groups = {sid: members(g) for sid, g in df[ring].groupby("scenario_id")}
    params = gnn_params()
    snaps = {d: snapshot(df, n_nodes, sizes, d, params["max_nb"]) for d in range(n_days)}
    tens = {d: day_tensors(df, d) for d in range(n_days)}
    saved = pd.read_csv(path("data", "gnn_preds")).set_index("txn_id")

    res, prauc = [], {}
    te_mask = df.day >= va_end
    for s in seeds:
        if s == seeds[0]:                                # the deployed model
            model = context()[3]
            p = saved.loc[df.txn_id[te_mask], f"gnn_prob_s{s}"].values
            m = {"PR_AUC": average_precision_score(df.is_fraud[te_mask], p)}
            src = "deployed graphsage.pt"
        else:
            model, _, m, _ = run(df, snaps, tens, s, epochs, True, params=params)
            src = "trained here"
        prauc[s] = (m["PR_AUC"], src)
        for r in target.itertuples():
            rec = score_txn(r, model, groups)
            if rec is not None:
                res.append({**rec, "seed": s, "period": "test" if r.day >= va_end else "validation"})
        print(f"seed {s}: test PR-AUC {m['PR_AUC']:.3f}, {sum(x['seed'] == s for x in res)} transactions "
              f"({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(res)

    def table(sub):
        per_seed = sub.groupby("seed")
        lines = ["| Ground truth | " + " | ".join(f"precision@{k}" for k in KS) + " | random ranking |",
                 "|---|" + "---|" * (len(KS) + 1)]
        for name, label in (("strict", "ring accounts (strict)"), ("broad", "ring event incl. other victims (broad)")):
            cells = [ms(per_seed[f"{name}_p@{k}"].mean()) for k in KS]
            lines.append(f"| {label} | " + " | ".join(cells) + f" | {ms(per_seed[f'{name}_base'].mean())} |")
        return "\n".join(lines)

    test = res[res.period == "test"]
    by = test.groupby(["scenario", "seed"])[[f"strict_p@{k}" for k in KS]].mean().groupby("scenario")
    n_by = test[test.seed == seeds[0]].groupby("scenario").size()
    scen_md = ["| scenario | n | " + " | ".join(f"strict p@{k}" for k in KS) + " |", "|---|---|" + "---|" * len(KS)]
    for sc, g in by:
        scen_md.append(f"| {sc} | {n_by.get(sc, 0)} | " + " | ".join(ms(g[f"strict_p@{k}"]) for k in KS) + " |")
    n_test = test[test.seed == seeds[0]]
    n_all = res[res.seed == seeds[0]]
    body = f"""Run {datetime.date.today():%d %b %Y}, `ml/graph/experiment_f.py`, mean ± std over GraphSAGE seeds {seeds} (each model
trained with the deployed settings). Test PR-AUC of the models: {"; ".join(f"seed {k} {v[0]:.3f} ({v[1]})" for k, v in prauc.items())}.
Candidates are ranked by GraphSAGE edge importance (gradient saliency); the snapshot holds only edges from earlier
days, so same-day forwards are never visible.

**Test days** ({va_end}-{n_days - 1}): {len(n_test)} mule-ring fraud transactions with at least one neighbour in their
2-hop snapshot graph (median {int(n_test.n_cand.median())} candidate nodes).

{table(test)}

By row type (test days, strict ground truth):
{chr(10).join(scen_md)}

**Validation + test days** ({tr_end}-{n_days - 1}, more transactions; the model never trains on these days):
{len(n_all)} transactions (median {int(n_all.n_cand.median())} candidate nodes).

{table(res)}
"""
    print(body)
    upsert_section(f"{path('out', 'docs')}/results_gnn.md", "Experiment F - edge importance vs true mule rings", body)
    res.to_csv(f"{path('out', 'docs')}/results_experiment_f.csv", index=False)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
