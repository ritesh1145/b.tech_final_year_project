"""
graph_service.py - graph-level explanation for a transaction.

Combines (1) Pareekshit's evidence subgraph (ml/graph/evidence.py, uses only earlier events)
and (2) optional GraphSAGE edge importance (ml/graph/edge_importance.py, needs torch).
If torch or the GraphSAGE model is missing, the app still works and simply omits importance.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "graph"))
sys.path.insert(0, str(ROOT / "ml"))
from config import path  # noqa: E402  (data paths from config.yaml)

EVENTS, ERROR, HAS_IMPORTANCE = None, "", False
try:
    from evidence import build_evidence, load_events
    EVENTS = load_events(path("data", "raw"))
except Exception as e:                                   # noqa: BLE001
    ERROR = f"{type(e).__name__}: {e}"

try:
    from edge_importance import edge_importance
    HAS_IMPORTANCE = (Path(path("out", "models")) / "graphsage.pt").exists()
except Exception:                                        # torch not installed -> skip importance
    HAS_IMPORTANCE = False


def evidence_for_txn(txn_id: str):
    if EVENTS is None or txn_id not in EVENTS.index:
        return None
    ev = build_evidence(EVENTS, txn_id)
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
    if EVENTS is None:
        return None
    rows = EVENTS[EVENTS.receiver_vpa == vpa]
    if rows.empty:
        return None
    return evidence_for_txn(rows.index[-1])              # most recent payment to this payee
