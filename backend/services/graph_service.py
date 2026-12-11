"""
graph_service.py - graph-level explanation and the live GraphSAGE score for a transaction.

Combines (1) Pareekshit's evidence subgraph (ml/graph/evidence.py, uses only earlier events),
(2) optional GraphSAGE edge importance (ml/graph/edge_importance.py, needs torch) and
(3) the live GraphSAGE score graph_score(), fused into /api/precheck and /api/analyze-txn by fuse()
    (fusion weights, calibration and thresholds from ml/fusion_live.py: <models>/fusion_<kind>.joblib).
If torch or the GraphSAGE model is missing, the app still works: no importance, and the checks use the
XGBoost-only score. /api/health (graph_score) says which, and why.
Edge importance is NOT computed inside a check: it costs tens of ms (p95 149 ms on v3, docs/results_latency.md) and
would slow the checks around it. importance_for_txn() computes it only when the graph view asks for it
(GET /api/graph-importance/{txn_id}), with a small LRU cache; the output is the same as the old inline version
(ml/evaluation/importance_parity.py). GRAPH_IMPORTANCE=0 turns it off.

Live score: the GraphSAGE embeddings of the graph before a day are computed once per day in a background thread
(~0.2 s on v2, ~0.5 s on v3) and cached; a check then runs only the small head network (~0.3 ms). The current
graph (all stored history) is prepared at start-up. A check whose day is not prepared yet, or whose graph score
takes longer than GRAPH_SCORE_BUDGET_MS (default 50), falls back to XGBoost alone and is counted in /api/health.
GRAPH_SCORE=0 turns the live score off.
Replays of past days (dashboard): the embeddings of every test-period day are prepared in the background after
"now" is ready (GRAPH_PREPARE_TEST=0 turns that off), and the cache holds the whole test period plus "now"
(GRAPH_CACHE_DAYS overrides the number of days; "now" is pinned and never evicted). Before, the cache held 8 days,
so most replays spread over the test period fell back to XGBoost alone.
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


IMPORTANCE_CACHE_SIZE = int(os.environ.get("GRAPH_IMPORTANCE_CACHE", "256"))
_imp_cache: "dict[str, dict]" = {}                     # txn_id -> raw edge_importance() result, insertion = LRU order
_imp_lock = threading.Lock()
# edge_importance runs a torch gradient pass and sets masks on the shared model. It runs in ONE dedicated thread:
# one at a time (masks), and torch's per-thread state is not rebuilt in every request thread (running it in
# FastAPI's request threads made memory grow by ~0.3 MB per request; one thread keeps it flat).
_IMP_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edge-importance")


def _importance_raw(txn_id: str) -> dict:
    """edge_importance(txn_id, top=40), cached: it is a pure function of the transaction (graph of days < its day)."""
    with _imp_lock:
        hit = _imp_cache.pop(txn_id, None)
        if hit is not None:
            _imp_cache[txn_id] = hit
            return hit
    imp = _IMP_POOL.submit(edge_importance, txn_id, 40).result()
    with _imp_lock:
        _imp_cache[txn_id] = imp
        while len(_imp_cache) > IMPORTANCE_CACHE_SIZE:
            _imp_cache.pop(next(iter(_imp_cache)))
    return imp


def _attach_importance(ev: dict, txn_id: str) -> dict:
    """Adds importance_available, per-edge importance and graphsage_prob to an evidence dict (same as before)."""
    ev["importance_available"] = False
    if HAS_IMPORTANCE:
        try:
            imp = _importance_raw(txn_id)
            lookup = {frozenset((e["source"], e["target"])): e["importance"] for e in imp["top_edges"]}
            for e in ev["edges"]:
                e["importance"] = lookup.get(frozenset((e["source"], e["target"])))
            ev["graphsage_prob"] = imp["graphsage_prob"]
            ev["importance_available"] = True
        except Exception as ex:                          # noqa: BLE001
            ev["importance_error"] = f"{type(ex).__name__}: {ex}"
    return ev


def evidence_for_txn(txn_id: str, importance: bool = False):
    """Evidence subgraph (~1 ms). Edge importance only if asked (importance=True); the graph view gets it from
    importance_for_txn() instead, so a check never waits for it."""
    if INDEX is None or txn_id not in EVENTS.index:
        return None
    ev = INDEX.build(txn_id)
    if importance:
        return _attach_importance(ev, txn_id)
    ev["importance_available"] = False
    ev["importance_on_request"] = HAS_IMPORTANCE      # the graph view can ask GET /api/graph-importance/{txn_id}
    return ev


def importance_for_txn(txn_id: str):
    """Edge importance for the graph view: {txn_id, importance_available, graphsage_prob, edges, [importance_error]}.
    edges = the evidence edges of evidence_for_txn() with "importance" filled in, in the same order."""
    if INDEX is None or txn_id not in EVENTS.index:
        return None
    ev = _attach_importance(INDEX.build(txn_id), txn_id)
    out = {k: ev[k] for k in ("txn_id", "importance_available", "edges")}
    for k in ("graphsage_prob", "importance_error"):
        if k in ev:
            out[k] = ev[k]
    if not HAS_IMPORTANCE:
        out["importance_error"] = IMPORTANCE_ERROR
    return out


def evidence_for_vpa(vpa: str):
    g = INDEX.groups["receiver_vpa"].get(vpa) if INDEX is not None else None
    if g is None:
        return None
    return evidence_for_txn(EVENTS.index[g[0][-1]])      # most recent payment to this payee


# ---------------- live GraphSAGE score (fused into /api/precheck and /api/analyze-txn) ----------------
BUDGET_MS = float(os.environ.get("GRAPH_SCORE_BUDGET_MS", "50"))
GNN = {"state": "off", "error": None, "calls": 0, "used": 0, "fallbacks": Counter(), "prepare_s": [],
       "test_days": 0, "test_prepared_s": None}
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
        from config import split_days
        va_end = split_days(SCORER.df.timestamp)[1]
        test_days = list(range(va_end, SCORER.n_days))
        SCORER.keep = int(os.environ.get("GRAPH_CACHE_DAYS", len(test_days)))
        now = SCORER.t0 + np.timedelta64(SCORER.n_days, "D")
        SCORER.pin(now)                                  # live checks ("now") always find their day
        GNN["prepare_s"].append(round(SCORER.prepare(now), 3))
        GNN.update(state="ready", error=None)
        if os.environ.get("GRAPH_PREPARE_TEST", "1") != "0":
            GNN["test_days"] = len(test_days)
            t = time.perf_counter()
            with _PLOCK:
                _PENDING.update(test_days)
            futs = [_POOL.submit(_prepare_job, SCORER.t0 + np.timedelta64(d, "D")) for d in test_days]
            for f in futs:
                f.result()
            GNN["test_prepared_s"] = round(time.perf_counter() - t, 2)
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


def wait_test_prepared(timeout: float = 600) -> bool:
    """For scripts: wait until the start-up preparation of the test-period days is done."""
    t = time.time()
    while GNN["state"] in ("loading", "ready") and GNN["test_days"] and GNN["test_prepared_s"] is None \
            and time.time() - t < timeout:
        time.sleep(0.2)
    return GNN["test_prepared_s"] is not None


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
            "cache_mb": round(SCORER.cache_bytes() / 2**20, 1) if SCORER else 0,
            "test_days_prepared_in_s": GNN["test_prepared_s"],
            "embedding_refresh_s": GNN["prepare_s"][-5:]}
