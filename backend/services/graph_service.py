"""
graph_service.py - graph-level explanation and the live GraphSAGE score for a transaction.

Combines (1) Pareekshit's evidence subgraph (ml/graph/evidence.py, uses only earlier events),
(2) optional GraphSAGE edge importance (ml/graph/edge_importance.py, needs torch) and
(3) the live GraphSAGE score graph_score(), fused into /api/precheck and /api/analyze-txn by fuse()
    (fusion weights, calibration and thresholds from ml/fusion_live.py: <models>/fusion_<kind>.joblib).
If torch or the GraphSAGE model is missing, the app still works: no importance, and the checks use the
XGBoost-only score. /api/health (graph_score) says which, and why.
Importance costs ~35 ms mean / ~80 ms p95 per check (docs/results_graph_speed.md); GRAPH_IMPORTANCE=0 turns it off.

Live score: the GraphSAGE embeddings of the graph before a day are computed once per day in a background thread
(~0.2 s on v2, ~0.5 s on v3) and cached; a check then runs only the small head network (~0.3 ms). The current
graph (all stored history) is prepared at start-up. A check whose day is not prepared yet, or whose graph score
takes longer than GRAPH_SCORE_BUDGET_MS (default 50), falls back to XGBoost alone and is counted in /api/health.
GRAPH_SCORE=0 turns the live score off.
"""
import os
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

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


# ---------------- live GraphSAGE score (fused into /api/precheck and /api/analyze-txn) ----------------
BUDGET_MS = float(os.environ.get("GRAPH_SCORE_BUDGET_MS", "50"))
GNN = {"state": "off", "error": None, "calls": 0, "used": 0, "fallbacks": Counter(), "prepare_s": []}
SCORER, FUSION = None, {}
_LAT = deque(maxlen=2000)
_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="graph-score")   # one day at a time
_PENDING, _PLOCK = set(), threading.Lock()


def _init():
    global SCORER
    try:
        from live_score import GraphScorer
        for kind in ("precheck", "full"):
            f = Path(path("out", "models")) / f"fusion_{kind}.joblib"
            if f.exists():
                FUSION[kind] = joblib.load(f)
        if not FUSION:
            raise FileNotFoundError("no fusion_*.joblib (run: python ml/fusion_live.py)")
        SCORER = GraphScorer(path("data", "raw"))
        GNN["prepare_s"].append(round(SCORER.prepare(SCORER.t0 + np.timedelta64(SCORER.n_days, "D")), 3))
        GNN.update(state="ready", error=None)
    except Exception as e:                               # noqa: BLE001 - torch / model / fusion missing -> XGBoost only
        GNN.update(state="error", error=f"{type(e).__name__}: {e}")


if os.environ.get("GRAPH_SCORE", "1") == "0":
    GNN["error"] = "turned off (GRAPH_SCORE=0)"
else:
    GNN["state"] = "loading"
    threading.Thread(target=_init, name="graph-score-init", daemon=True).start()


def wait_ready(timeout: float = 300) -> bool:
    """For scripts and tests: wait until the live score is loaded (or failed)."""
    t = time.time()
    while GNN["state"] == "loading" and time.time() - t < timeout:
        time.sleep(0.2)
    return GNN["state"] == "ready"


def _prepare_job(d_ts):
    try:
        GNN["prepare_s"].append(round(SCORER.prepare(d_ts), 3))
    finally:
        with _PLOCK:
            _PENDING.discard(SCORER.day(d_ts))


def prepare(ts, wait: bool = True):
    """Computes the embeddings for ts's day in the background thread. wait=True blocks until they are ready
    (replays and tests); live checks never wait, they fall back for that one check."""
    if SCORER is None or SCORER.ready(ts):
        return
    d = SCORER.day(ts)
    with _PLOCK:
        fut = None if d in _PENDING else _POOL.submit(_prepare_job, ts)
        if fut is not None:
            _PENDING.add(d)
    if wait:
        if fut is not None:
            fut.result()
        while not SCORER.ready(ts):
            time.sleep(0.01)


def _fallback(reason: str) -> dict:
    GNN["fallbacks"][reason] += 1
    return {"graphsage_prob": None, "used": False, "reason": reason}


def graph_score(user_id: str, payee: Optional[str], device_id: Optional[str], amount: float, ts) -> dict:
    """GraphSAGE probability for this payment, or graphsage_prob None with the reason it was skipped."""
    GNN["calls"] += 1
    if GNN["state"] != "ready":
        return _fallback(f"graph model {GNN['state']}")
    if not SCORER.ready(ts):
        prepare(ts, wait=False)
        return _fallback("graph embeddings for this day not ready yet")
    t0 = time.perf_counter()
    try:
        out = SCORER.score(user_id, payee, device_id, amount, ts)
    except Exception as e:                               # noqa: BLE001
        return _fallback(f"{type(e).__name__}: {e}")
    ms = (time.perf_counter() - t0) * 1000
    _LAT.append(ms)
    if out is None:
        return _fallback("graph embeddings for this day not ready yet")
    if ms > BUDGET_MS:
        return _fallback(f"graph score slower than {BUDGET_MS:g} ms")
    return {**out, "ms": round(ms, 3)}


def fuse(kind: str, xgb_raw: float, g: dict, xgb_version: Optional[str] = None) -> Optional[dict]:
    """Fused, calibrated score and its thresholds (kind 'precheck' or 'full'); None = use XGBoost alone.
    A fusion file only applies to the XGBoost model it was fitted with (after ml/retrain.py promotes a new
    model, re-run ml/fusion_live.py; until then the check uses XGBoost alone)."""
    f = FUSION.get(kind)
    if f is None or g.get("graphsage_prob") is None:
        return None
    if xgb_version and f["xgb_version"] != xgb_version:
        g.update(reason=f"fusion was fitted for {f['xgb_version']}, model is {xgb_version}")
        GNN["fallbacks"]["fusion out of date"] += 1
        return None
    s = f["w"] * float(xgb_raw) + (1 - f["w"]) * g["graphsage_prob"]
    GNN["used"] += 1
    return {"score": float(f["calibrator"].predict(np.array([s], dtype=np.float64))[0]), "thresholds": f["thresholds"],
            "w": f["w"], "version": f["version"]}


def contribution(xgb_raw: float, g: dict, fused: Optional[dict]) -> float:
    """How much the graph moved the fused score before calibration: (1 - w) x (GraphSAGE - XGBoost).
    Positive = the graph pushed the score up."""
    if not fused:
        return 0.0
    return round((1 - fused["w"]) * (g["graphsage_prob"] - float(xgb_raw)), 3)


def reason(graph: dict) -> Optional[str]:
    """One plain-language reason line when the graph pushed the score up (>= 0.01), else None."""
    if not graph.get("fused") or graph.get("contribution", 0) < 0.01:
        return None
    return (f"The network of accounts around this payment looks like known fraud patterns "
            f"(graph model score {graph['graphsage_prob']:.2f})")


def band(p: float, t: dict) -> str:
    return "High" if p >= t["high"] else "Medium" if p >= t["medium"] else "Low"


def graph_info() -> dict:
    lat = np.array(_LAT) if _LAT else None
    return {"state": GNN["state"], "error": GNN["error"], "budget_ms": BUDGET_MS, "calls": GNN["calls"],
            "fused": GNN["used"], "fallbacks": dict(GNN["fallbacks"]),
            "fusion": {k: {"w": v["w"], "version": v["version"], "thresholds": v["thresholds"]} for k, v in FUSION.items()},
            "score_ms_p50_p95": [round(float(np.percentile(lat, q)), 3) for q in (50, 95)] if lat is not None else None,
            "days_cached": len(SCORER.cache) if SCORER else 0,
            "embedding_refresh_s": GNN["prepare_s"][-5:]}
