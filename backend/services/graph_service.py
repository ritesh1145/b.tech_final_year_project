"""
graph_service.py - graph-level explanation for a transaction.

Combines (1) Pareekshit's evidence subgraph (ml/graph/evidence.py, uses only earlier events)
and (2) optional GraphSAGE edge importance (ml/graph/edge_importance.py, needs torch).
If torch or the GraphSAGE model is missing, the app still works and simply omits importance.
Importance costs ~35 ms mean / ~80 ms p95 per check (docs/results_graph_speed.md); GRAPH_IMPORTANCE=0 turns it off.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "graph"))
sys.path.insert(0, str(ROOT / "ml"))
from config import path  # noqa: E402  (data paths from config.yaml)

EVENTS, INDEX, ERROR, HAS_IMPORTANCE, IMPORTANCE_ERROR = None, None, "", False, ""
try:
    from evidence import EventIndex, load_events
    EVENTS = load_events(path("data", "raw"))
    INDEX = EventIndex(EVENTS)                           # per-payee/device/user rows: ~1 ms per request instead of a full-table scan
except Exception as e:                                   # noqa: BLE001
    ERROR = f"{type(e).__name__}: {e}"

if os.environ.get("GRAPH_IMPORTANCE", "1") == "0":
    IMPORTANCE_ERROR = "turned off (GRAPH_IMPORTANCE=0)"
else:
    try:
        from edge_importance import edge_importance
        HAS_IMPORTANCE = (Path(path("out", "models")) / "graphsage.pt").exists()
        IMPORTANCE_ERROR = "" if HAS_IMPORTANCE else "graphsage.pt not found"
    except Exception as e:                               # noqa: BLE001 - torch not installed -> skip importance
        IMPORTANCE_ERROR = f"{type(e).__name__}: {e}"    # shown in /api/health, so a broken install is not silent


def evidence_for_txn(txn_id: str):
    if INDEX is None or txn_id not in EVENTS.index:
        return None
    ev = INDEX.build(txn_id)
    ev["importance_available"] = False
    if HAS_IMPORTANCE:
        try:
            imp = edge_importance(txn_id, top=40)
            lookup = {frozenset((e["source"], e["target"])): e["importance"] for e in imp["top_edges"]}
            for e in ev["edges"]:
                e["importance"] = lookup.get(frozenset((e["source"], e["target"])))
            ev["graphsage_prob"] = imp["graphsage_prob"]
            ev["importance_available"] = True
        except Exception as ex:                          # noqa: BLE001
            ev["importance_error"] = f"{type(ex).__name__}: {ex}"
    return ev


def evidence_for_vpa(vpa: str):
    g = INDEX.groups["receiver_vpa"].get(vpa) if INDEX is not None else None
    if g is None:
        return None
    return evidence_for_txn(EVENTS.index[g[0][-1]])      # most recent payment to this payee
