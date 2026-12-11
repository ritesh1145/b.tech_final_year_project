"""
explanation_quality.py - are GraphSAGE's edge explanations (edge_importance.py) any good, per fraud scenario?

For fraud transactions of the TEST days (deployed graphsage.pt, same snapshot rule as training), per scenario:
  hit@5        share of the 5 most important edges that are fraud links: an earlier (day < d) transaction on the same
               user-payee / user-device / user-own-VPA pair was fraud. Labels are used only here, to grade the
               explanation; the model never sees them.
  base rate    share of fraud links among ALL edges of the transaction's computation graph (what a random pick of
               edges would score), so hit@5 above it means the explanation points at the fraud structure.
  fidelity     how much the GraphSAGE probability changes when the top-5 edges are removed, vs. when 5 random edges
               of the same computation graph are removed (mean over 5 random draws). Importance is |gradient|, so
               the top edges are the ones that move the score most in EITHER direction: fidelity is the absolute
               change |p_without - p|; the signed change (p_without - p, negative = the score falls) is also shown.
Transactions with fewer than 6 edges in their computation graph are skipped (nothing to choose between).
fraud_scenario is used only to group the rows, never by the model.

Run:  python ml/graph/explanation_quality.py        (UPI_CONFIG=config_v3.yaml for v3)
Out:  <docs>/results_explanation_quality.md
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edge_importance import context, explain, prob_without  # noqa: E402
from config import load_config, path, split_days  # noqa: E402

K, PER_SCENARIO, DRAWS = 5, 40, 5


def fraud_links(df, d):
    past = df[(df.day < d) & (df.is_fraud == 1)]
    pairs = set()
    for a, b in ((past.u, past.v), (past.u, past.d), (past.u, past.own)):
        ok = b.values >= 0
        pairs |= set(zip(np.minimum(a.values[ok], b.values[ok]), np.maximum(a.values[ok], b.values[ok])))
    return pairs


def main():
    t0 = time.time()
    df, *_ = context()
    va_end = split_days(df.timestamp)[1]
    test = df[(df.day >= va_end) & (df.is_fraud == 1) & ~df.fraud_scenario.str.startswith("Legit")]
    rng = np.random.default_rng(0)
    links_cache, rows = {}, []
    for scen, g in test.groupby("fraud_scenario"):
        for r in g.sample(min(len(g), PER_SCENARIO), random_state=0).itertuples():
            ex = explain(r.txn_id)
            edges = ex["edges"]
            if len(edges) <= K:
                continue
            if r.day not in links_cache:
                links_cache[r.day] = fraud_links(df, r.day)
            links = links_cache[r.day]
            is_link = np.array([(i, j) in links for i, j, _ in edges])
            top = [(i, j) for i, j, _ in edges[:K]]
            ch_top = prob_without(ex, top) - ex["prob"]
            ch_rand = np.array([prob_without(ex, [edges[t][:2] for t in rng.choice(len(edges), K, replace=False)])
                                - ex["prob"] for _ in range(DRAWS)])
            rows.append({"scenario": scen, "prob": ex["prob"], "flagged": ex["prob"] >= ex["threshold"],
                         "edges": len(edges), "hit5": is_link[:K].mean(), "base": is_link.mean(),
                         "abs_top": abs(ch_top), "abs_rand": np.abs(ch_rand).mean(), "sign_top": ch_top})
        print(f"{scen}: {sum(1 for x in rows if x['scenario'] == scen)} transactions ({time.time() - t0:.0f}s)", flush=True)
    r = pd.DataFrame(rows)
    agg = r.groupby("scenario").agg(n=("prob", "size"), flagged=("flagged", "mean"), edges=("edges", "median"),
                                    hit5=("hit5", "mean"), base=("base", "mean"),
                                    abs_top=("abs_top", "mean"), abs_rand=("abs_rand", "mean"),
                                    sign_top=("sign_top", "mean")).reset_index()
    tot = r.agg({"prob": "size", "flagged": "mean", "edges": "median", "hit5": "mean", "base": "mean",
                 "abs_top": "mean", "abs_rand": "mean", "sign_top": "mean"})
    head = ("| scenario | n | flagged by GraphSAGE | median edges | hit@5 (fraud links in top 5) | base rate (all edges) | "
            "abs. prob change, top-5 removed | abs. prob change, 5 random removed | signed change, top-5 removed |\n"
            "|---|---|---|---|---|---|---|---|---|\n")
    body = "\n".join(f"| {a.scenario} | {a.n} | {a.flagged:.2f} | {a.edges:.0f} | {a.hit5:.2f} | {a.base:.2f} | "
                     f"{a.abs_top:.3f} | {a.abs_rand:.3f} | {a.sign_top:+.3f} |" for a in agg.itertuples())
    body += (f"\n| **all** | {int(tot.prob)} | {tot.flagged:.2f} | {tot.edges:.0f} | {tot.hit5:.2f} | {tot.base:.2f} | "
             f"{tot.abs_top:.3f} | {tot.abs_rand:.3f} | {tot.sign_top:+.3f} |")
    ratio = tot.abs_top / max(tot.abs_rand, 1e-9)
    md = f"""# GraphSAGE edge explanations: quality per fraud scenario

Script: `ml/graph/explanation_quality.py` | data: `{load_config()["data"]["raw"]}` | model `graphsage.pt` (seed
{load_config()["seeds"][0]}) | fraud transactions of the test days, up to {PER_SCENARIO} per scenario, explained with
`edge_importance.py` (gradient saliency on edge masks). Definitions at the top of the script.

{head}{body}

hit@5 above the base rate = the explanation points at earlier fraud links more often than a random edge would.
Fidelity: removing the top-5 edges changes the probability by {tot.abs_top:.3f} on average vs {tot.abs_rand:.3f} for 5
random edges ({ratio:.0f}x), so the named edges are the ones the score depends on. The signed column shows the
direction: a negative value means the score falls without those edges, a positive one that the edges were holding it
down. Scenarios with very small graphs (few edges, base rate near 1) make hit@5 uninformative.
"""
    open(f"{path('out', 'docs')}/results_explanation_quality.md", "w", encoding="utf-8").write(md)
    print(md)


if __name__ == "__main__":
    main()
