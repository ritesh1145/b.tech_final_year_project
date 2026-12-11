"""
paper_figures.py - figures for the graph / GNN sections of the paper (matplotlib only).

  architecture.png          phone app / dashboard -> FastAPI -> Redis feature store -> XGBoost + live GraphSAGE
                            fusion -> SHAP -> fraud type -> playbook -> storage and live alerts
  evidence_importance.png   the evidence graph of one real test-period mule fan-in fraud with GraphSAGE edge importance
                            (the same data the dashboard's graph view shows: ml/graph/evidence.py + edge_importance.py)
  retrain_weekly.png        Experiment H, weekly PR-AUC / recall at High / alert share of the three strategies, from
                            <v3 docs>/results_retrain_weekly.csv and results_retrain_events.csv (promotions marked)

Run:  UPI_CONFIG=config_v3.yaml python ml/graph/paper_figures.py
Out:  docs/images/architecture.png, docs/images/evidence_importance.png, docs/images/retrain_weekly.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import load_config, path, split_days  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "docs", "images")


# ----------------------------------------------------------------------------- 1. architecture
def box(ax, x, y, w, h, text, color, fs=9):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#333333", lw=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, a, b, text="", rad=0.0, fs=7.5, off=(0, 0.13), style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13, lw=1.2, color="#444444",
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", va="bottom",
                fontsize=fs, color="#333333")


def architecture():
    C = {"client": "#d6eaf8", "api": "#fdebd0", "store": "#e8daef", "model": "#d5f5e3", "xai": "#fcf3cf",
         "out": "#fadbd8"}
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")
    # clients
    box(ax, 1.2, 5.0, 2.0, 0.8, "Android app\n(before the UPI PIN)", C["client"])
    box(ax, 1.2, 3.4, 2.0, 0.8, "Analyst dashboard\n(React)", C["client"])
    # API
    box(ax, 3.9, 4.2, 1.9, 1.5, "FastAPI\n/api/precheck\n/api/analyze-txn\n/api/analyze-sms", C["api"])
    arrow(ax, (2.2, 5.0), (2.95, 4.55), "payment details", off=(-0.05, 0.2), style="<|-|>")
    arrow(ax, (2.2, 3.4), (2.95, 3.85), "replay / SMS", off=(-0.1, -0.33), style="<|-|>")
    ax.text(3.9, 3.33, "answers with the risk band,\nreasons and advice (p95 < 200 ms)", ha="center", va="top",
            fontsize=7.3, color="#333333")
    ax.text(3.6, 2.75, "graph view: evidence graph +\nedge importance on request\nGET /api/graph-importance/{id}",
            ha="center", va="top", fontsize=7, color="#555555", style="italic")
    # feature store
    box(ax, 6.5, 5.5, 2.1, 0.8, "Redis feature store\nuser / payee / device history", C["store"])
    arrow(ax, (4.85, 4.6), (5.45, 5.35), "read before,\nwrite after", off=(-0.35, 0.02))
    # models
    box(ax, 6.5, 4.05, 2.1, 0.75, "XGBoost\n(history + graph features)", C["model"])
    box(ax, 6.5, 2.85, 2.1, 0.85, "live GraphSAGE score\n(daily embeddings of the\ngraph before today)", C["model"])
    box(ax, 9.1, 3.45, 1.8, 0.95, "fusion\nw * XGB + (1-w) * GNN\ncalibrated, banded", C["model"])
    arrow(ax, (4.85, 4.15), (5.45, 4.05))
    arrow(ax, (4.85, 3.85), (5.45, 2.95))
    arrow(ax, (6.5, 5.1), (6.5, 4.45))
    arrow(ax, (7.55, 4.0), (8.2, 3.65))
    arrow(ax, (7.55, 2.9), (8.2, 3.25))
    ax.text(9.1, 2.75, "falls back to XGBoost alone if the\ngraph score is late or missing", ha="center", va="top",
            fontsize=7, color="#555555", style="italic")
    # explanation chain
    box(ax, 11.6, 5.3, 2.2, 0.7, "SHAP reasons\n(+ graph reason line)", C["xai"])
    box(ax, 11.6, 4.25, 2.2, 0.7, "fraud type\n(categorizer)", C["xai"])
    box(ax, 11.6, 3.2, 2.2, 0.7, "playbook advice\n(English / Hindi)", C["xai"])
    arrow(ax, (10.0, 3.75), (10.5, 5.15))
    arrow(ax, (11.6, 4.95), (11.6, 4.6))
    arrow(ax, (11.6, 3.9), (11.6, 3.55))
    # outputs
    box(ax, 11.6, 1.7, 2.2, 0.8, "MongoDB storage\nchecks, feedback, reports", C["out"])
    box(ax, 8.6, 0.6, 2.3, 0.7, "live alerts\n(WebSocket)", C["out"])
    box(ax, 7.0, 1.75, 2.8, 0.7, "retraining loop + drift (/api/drift)\nshadow model, promote / rollback", C["out"])
    arrow(ax, (11.6, 2.85), (11.6, 2.1))
    arrow(ax, (10.5, 1.5), (9.75, 0.75))
    arrow(ax, (10.5, 1.75), (8.4, 1.75), "labels, feedback", off=(0, 0.04))
    ax.plot([7.45, 1.2], [0.6, 0.6], color="#444444", lw=1.2)
    arrow(ax, (1.2, 0.6), (1.2, 2.98), "", off=(0, 0))
    ax.text(4.3, 0.65, "Medium / High alerts pushed to the dashboard", ha="center", va="bottom", fontsize=7.3,
            color="#333333")
    arrow(ax, (5.7, 1.95), (5.45, 3.95), "", rad=-0.45)
    ax.text(4.95, 2.05, "promoted\nXGBoost model", ha="center", fontsize=7, color="#333333")
    ax.set_title("System architecture: pre-payment risk check with live graph fusion", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{OUT}/architecture.png", dpi=160)
    plt.close(fig)
    print(f"Saved {OUT}/architecture.png")


# ----------------------------------------------------------------------------- 2. evidence + importance
def evidence_importance():
    from evidence import EventIndex, load_events
    from edge_importance import edge_importance
    ev_df = load_events(path("data", "raw"))
    idx = EventIndex(ev_df)
    day = (ev_df.timestamp - ev_df.timestamp.min()).dt.days
    test = ev_df[(day >= split_days(ev_df.timestamp)[1]) & (ev_df.is_fraud == 1)
                 & (ev_df.fraud_scenario == "Mule Fan-In")]
    best = None
    for tid in test.index[:60]:                       # the one whose evidence has the most edges with importance
        ev = idx.build(tid)
        if not 6 <= len(ev["edges"]) <= 14:
            continue
        imp = edge_importance(tid, top=40)
        look = {frozenset((e["source"], e["target"])): e["importance"] for e in imp["top_edges"]}
        n = sum(frozenset((e["source"], e["target"])) in look for e in ev["edges"] if not e.get("current"))
        if best is None or n > best[0]:
            best = (n, tid, ev, look, imp["graphsage_prob"])
    _, tid, ev, look, prob = best
    for e in ev["edges"]:
        e["importance"] = look.get(frozenset((e["source"], e["target"])))
    E = ev["edges"]
    cur = next((e for e in E if e["label"] == "this payment"), None)
    dev = next((e for e in E if e["label"] == "used device"), None)
    user = (cur or dev)["source"]
    pos = {user: (1.4, 2.0)}
    if cur:
        pos[cur["target"]] = (4.4, 2.0)
    if dev:
        pos[dev["target"]] = (1.4, 1.0)

    def spread(ids, x, y0, y1):
        for i, n in enumerate(ids):
            pos.setdefault(n, (x, (y0 + y1) / 2 if len(ids) == 1 else y0 + i * (y1 - y0) / (len(ids) - 1)))

    spread(list(dict.fromkeys(e["source"] for e in E if e["label"] == "earlier payment")), 7.2, 3.6, 0.4)
    spread(list(dict.fromkeys(e["source"] for e in E if e["label"] == "also used device")), 3.0, -0.3, -0.3)
    others = [e for e in E if e["label"] == "also used device"]
    for i, e in enumerate(others):
        pos[e["source"]] = (0.4 + i * 2.2 / max(len(others) - 1, 1), -0.4)
    usual = list(dict.fromkeys(e["target"] for e in E if e["label"] == "usual payee"))
    for i, n in enumerate(usual):
        pos.setdefault(n, (0.2 + i * 3.6 / max(len(usual) - 1, 1), 3.7))
    types = {n["id"]: n["type"] for n in ev["nodes"]}
    col = {"user": "#5dade2", "vpa": "#f0a030", "device": "#58d68d"}
    imps = [e["importance"] for e in E if e["importance"] is not None and not e.get("current")]
    mx = max(imps) if imps else 1.0
    cmap = plt.get_cmap("Reds")

    fig, ax = plt.subplots(figsize=(10, 6))
    for e in E:
        a, b = pos.get(e["source"]), pos.get(e["target"])
        if a is None or b is None:
            continue
        imp = e["importance"]
        if e.get("current"):
            c, w, ls = "#1b2430", 3.0, "-"
        elif imp is None:
            c, w, ls = "#b0b8c1", 1.2, "--"
        else:
            c, w, ls = cmap(0.35 + 0.65 * imp / mx), 1 + 5 * imp / mx, "-"
        ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=w, ls=ls, zorder=1)
        if imp is not None and not e.get("current"):
            ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.08, f"{imp:.2f}", fontsize=8, ha="center",
                    color="#7b1a12", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"), zorder=3)
    for n, (x, y) in pos.items():
        ax.scatter([x], [y], s=520, c=col.get(types.get(n), "#cccccc"), edgecolors="#333333", zorder=2)
        ax.text(x, y - 0.27, n if len(n) <= 26 else n[:25] + "…", ha="center", va="top", fontsize=8)
    for t, c in col.items():
        ax.scatter([], [], s=80, c=c, edgecolors="#333333", label={"vpa": "payee VPA"}.get(t, t))
    ax.plot([], [], color="#1b2430", lw=3, label="this payment")
    ax.plot([], [], color=cmap(0.9), lw=4, label="earlier link, GraphSAGE importance (thicker = larger)")
    ax.plot([], [], color="#b0b8c1", lw=1.2, ls="--", label="earlier link outside the top-40 edges")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8, frameon=False)
    s = ev["summary"]
    ax.set_title(f"Evidence graph of a test-period mule fan-in payment ({tid}); GraphSAGE fraud probability {prob:.2f}",
                 fontsize=10.5)
    ax.text(0.01, 0.99, "\n".join("- " + t for t in ev["explanation"][:4]), transform=ax.transAxes, va="top",
            fontsize=8, color="#333333")
    ax.margins(0.1)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{OUT}/evidence_importance.png", dpi=160)
    plt.close(fig)
    print(f"Saved {OUT}/evidence_importance.png ({tid}, {len(imps)} edges with importance, payee {s.get('payee')})")


# ----------------------------------------------------------------------------- 3. Experiment H
def retrain_weekly():
    d = os.path.join(ROOT, "docs", "v3")
    w = pd.read_csv(f"{d}/results_retrain_weekly.csv")
    ev = pd.read_csv(f"{d}/results_retrain_events.csv")
    budget = load_config()["risk"].get("alert_budget", 0.1)
    style = {"never": dict(color="#1f77b4", lw=3.2, ls="-", marker=None, zorder=1),
             "weekly": dict(color="#ff7f0e", lw=1.6, ls="-", marker="o", ms=4, zorder=3),
             "on drift": dict(color="#2ca02c", lw=1.4, ls="--", marker="s", ms=3.5, mfc="white", zorder=2)}
    promos = ev[(ev.strategy == "weekly") & ev.promote].groupby("week").size()
    n_seeds = w.seed.nunique()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharex=True)
    for ax, (col, title) in zip(axes, [("PR_AUC", "PR-AUC (calibrated score)"), ("Recall_High", "Recall at High"),
                                        ("Alert_rate", "Share of payments >= Medium")]):
        g = w.groupby(["strategy", "week"])[col].agg(["mean", "std"]).reset_index()
        for st in ["never", "weekly", "on drift"]:
            x = g[g.strategy == st]
            if x.empty:
                continue
            ax.plot(x.week, x["mean"], label=st, **style[st])
            if st != "on drift":
                ax.fill_between(x.week, x["mean"] - x["std"], x["mean"] + x["std"], color=style[st]["color"],
                                alpha=0.12, lw=0)
        if col == "Alert_rate":
            ax.axhline(budget, color="#555555", ls=":", lw=1)
            ax.text(13.2, budget, "alert budget", fontsize=7.5, va="bottom", ha="right", color="#555555")
        for wk, n in promos.items():
            ax.axvline(wk + 0.5, color="#ff7f0e", alpha=0.12 + 0.5 * n / n_seeds, lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("week of new data")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, title="retraining", title_fontsize=8)
    fig.suptitle("Experiment H (v3 stream, mean of 5 seeds, band = ± 1 std): 'on drift' never retrained, so it equals "
                 "'never'; orange lines = weeks after which the weekly loop promoted a model (darker = more seeds)",
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(f"{OUT}/retrain_weekly.png", dpi=160)
    plt.close(fig)
    print(f"Saved {OUT}/retrain_weekly.png (promotions per week, over {n_seeds} seeds: {promos.to_dict()})")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    architecture()
    retrain_weekly()
    evidence_importance()
