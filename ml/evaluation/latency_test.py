"""
latency_test.py - Experiment G: is a check fast enough to warn before the user pays? Target: p95 < 200 ms.

  1. Stage breakdown (in-process, one request at a time, 300 requests per path): parse, features, XGBoost,
     SHAP, fraud type + advice, graph evidence, storage - p50 / p95 / p99 per stage for the three API paths:
     /api/analyze-sms (text-only), /api/analyze-txn (full context; GraphSAGE edge importance is on request since 11 Dec 2026) and
     /api/precheck (pre-payment: Redis feature store read + write, calibrated precheck model), each with the
     live GraphSAGE score fused in (graph_service.graph_score + fuse) when it is available.
  2. End to end in-process: the same 300 requests through FastAPI's TestClient; reports the client time and the
     latency_ms the API measures itself.
  3. Load test over HTTP: starts its own uvicorn on port 8765 (STORAGE=memory, so it needs no MongoDB), with
     1 and 4 worker processes (edge importance available on request, as on the demo server). A third each of analyze-sms, analyze-txn and
     precheck requests; concurrent users with no pause, and a fixed (Poisson) arrival rate.

Dataset: the backend's default, config_v3.yaml (set UPI_CONFIG to change it). Edge importance needs torch; without
it the "on" rows are skipped and the report says why. The machine, versions and storage are written into the
report; laptop numbers are a lower bound on what a real server gives, not a production claim.

Run from the repo root:  python ml/evaluation/latency_test.py [--quick]     -> docs/results_latency.md
"""
import asyncio
import os
os.environ.setdefault("AUTH", "off")   # experiments call the API without an account (services/auth.py)
import platform
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
PORT = int(os.environ.get("LATENCY_PORT", 8765))
QUICK = "--quick" in sys.argv
N = 100 if QUICK else 300                          # requests per path in sections 1 and 2
USERS = [1, 10, 50] if QUICK else [1, 10, 50, 100]
WORKERS = [1] if QUICK else [1, 4]
SECONDS = 8 if QUICK else 15                      # per load level
RATES = {1: [10, 20, 30], 4: [20, 40, 60]}        # open-loop arrival rates (req/s) per worker count
TARGET_MS = 200
FAIL_OPEN_MS = 1500                               # the Android app gives up after 1.5 s and fails open

os.environ["STORAGE"] = "memory"
os.environ.setdefault("HASH_SALT", "latency-test-salt")
os.environ.setdefault("UPI_CONFIG", "config_v3.yaml")   # same default as the backend (v3 = demo / paper dataset)
os.environ["FEATURE_STORE_PRELOAD"] = "0"               # section 1 loads the store itself (in the foreground)
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(ROOT / "ml"))
from config import path, split_masks  # noqa: E402


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def p3(a):
    return f"{pct(a, 50):.1f} / {pct(a, 95):.1f} / {pct(a, 99):.1f}" if len(a) else "-"


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


# ---------------- inputs: test-period SMS, transactions and payments ----------------
raw = pd.read_csv(path("data", "raw"), parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
test = raw[split_masks(raw.timestamp)[2]]
from datetime import datetime  # noqa: E402
SMS = test[test.sms_text.notna()].sample(n=300, random_state=1)[["sms_text", "sender_header", "user_id"]].to_dict("records")
# Replays come from all 30 test days: since 11 Dec 2026 the live graph scorer caches every test-period day and
# prepares them at start-up (GRAPH_PREPARE_TEST, GRAPH_CACHE_DAYS in graph_service.py).
TXNS = test.sample(n=300, random_state=2).txn_id.tolist()
SERVICE_DAYS = test.set_index("txn_id").loc[TXNS].timestamp.dt.date.tolist()
is_pay = test.receiver_vpa.notna() & (test.txn_type.isin(["debit", "collect"]) if "txn_type" in test else True)
_pay = test[is_pay].sample(n=300, random_state=3)
PAYS = []                                         # no timestamp: "now", as the Android app sends it (the live
for r in _pay.itertuples():                       # graph for today is prepared at start-up)
    b = {"user_id": r.user_id, "payee_vpa": r.receiver_vpa, "amount": float(r.amount), "app": r.app,
         "device_id": r.device_id}
    if "channel" in test:
        b.update(channel=r.channel, user_vpa=r.user_vpa)
    PAYS.append(b)


# ---------------- 1 + 2. stage breakdown and in-process end to end ----------------
STAGES = ["parse", "features", "xgboost", "graph score + fusion", "shap", "category+advice", "graph evidence", "storage"]


def stage_breakdown():
    import services.storage as storage
    from services import category_service, features, graph_service, precheck_service as ps
    from services.ml_service import SERVICE, as_array
    from services.sms_parser import parse_sms

    t0 = time.perf_counter()
    features.ensure_loaded(background=False)                # dataset history -> in-memory Redis
    load_s = time.perf_counter() - t0
    has_imp, imp_err = graph_service.HAS_IMPORTANCE, graph_service.IMPORTANCE_ERROR
    gnn_ok = graph_service.wait_ready()
    t1 = time.perf_counter()
    for tid in TXNS:                                       # replays are past days: prepare their graphs first, as
        graph_service.prepare(SERVICE.raw.loc[tid].timestamp)   # the live server has today's graph ready
    prep_s = time.perf_counter() - t1
    times, totals, fused = {}, {}, {}

    def run(mode, body):
        t = {k: [] for k in STAGES}
        tot = []

        def clock(key, fn, *a):
            s = time.perf_counter()
            out = fn(*a)
            t[key].append((time.perf_counter() - s) * 1000)
            return out

        used = 0
        for i in range(N):
            n0 = {k: len(v) for k, v in t.items()}
            used += bool(body(i, clock))
            tot.append(sum(v[-1] for k, v in t.items() if len(v) > n0[k]))
        times[mode], totals[mode], fused[mode] = t, tot, used

    def text_only(i, clock):                               # as in /api/analyze-sms
        r = SMS[i % len(SMS)]
        p = clock("parse", parse_sms, r["sms_text"])
        X = clock("features", SERVICE.text_features, r["sms_text"], p)
        prob = clock("xgboost", lambda: SERVICE.text["model"].predict_proba(as_array(X))[0, 1])
        clock("shap", SERVICE._shap, "text", X)
        _, factors, _, band, _ = SERVICE._explain("text", X)            # untimed: reasons for the next stage
        clock("category+advice", category_service.classify, "text", X, r["sms_text"], p.contains_url_or_phone,
              r["sender_header"], factors, band, p.txn_type)
        resp = {"risk_score": float(prob), "risk_band": band, "model_version": "bench", "top_factors": []}
        clock("storage", lambda: storage.save_prediction(storage.new_pred_id(), resp, mode="text_only",
                                                         user_id=r["user_id"], payee=p.vpa,
                                                         features=X.iloc[0].to_dict(), sms_text=r["sms_text"]))

    def full_context(i, clock):                            # as in /api/analyze-txn
        tid = TXNS[i % len(TXNS)]
        X = clock("features", lambda: SERVICE.feat.loc[[tid], SERVICE.full["features"]])
        r = SERVICE.raw.loc[tid]
        p = clock("parse", parse_sms, r.sms_text)
        px = clock("xgboost", lambda: SERVICE.full["model"].predict_proba(as_array(X))[0, 1])
        payee = r.receiver_vpa if isinstance(r.receiver_vpa, str) else None
        fz = clock("graph score + fusion", lambda: graph_service.fuse(
            "full", px, graph_service.graph_score(r.user_id, payee, r.device_id, float(r.amount), r.timestamp),
            "xgboost-full-v1"))
        clock("shap", SERVICE._shap, "full", X)
        _, factors, _, band, _ = SERVICE._explain("full", X)            # untimed
        clock("category+advice", category_service.classify, "full", SERVICE.feat.loc[[tid]], r.sms_text,
              p.contains_url_or_phone, r.sender_header, factors, band, p.txn_type)
        clock("graph evidence", graph_service.evidence_for_txn, tid)
        resp = {"risk_score": 0.5, "risk_band": band, "model_version": "bench", "top_factors": []}
        clock("storage", lambda: storage.save_prediction(
            storage.new_pred_id(), resp, mode="full_context", user_id=r.user_id,
            payee=r.receiver_vpa if isinstance(r.receiver_vpa, str) else None,
            features=X.iloc[0].to_dict(), sms_text=r.sms_text, txn_id=tid))
        return fz is not None

    def precheck(i, clock):                                # as in /api/precheck (precheck_service.score + route)
        b = PAYS[i % len(PAYS)]
        ts = datetime.now()
        payee, ch = b["payee_vpa"].lower(), b.get("channel", "manual")
        txn = {"txn_id": f"bench{i}", "timestamp": pd.Timestamp(ts), "user_id": b["user_id"], "receiver_vpa": payee,
               "device_id": b["device_id"], "amount": b["amount"],
               "txn_type": "collect" if ch == "collect" else "debit", "user_vpa": b.get("user_vpa")}

        def feats():                                       # Redis read before + write after, then payment features
            live = features.check_and_record(txn)
            f = {**ps.payment_features(b["amount"], ts, payee, b["app"], ch), **live}
            return f, np.array([[f.get(c, 0.0) for c in ps.FEATURES]], dtype=np.float32)
        f, x = clock("features", feats)
        raw_p = clock("xgboost", lambda: float(ps.MODEL.predict_proba(x)[0, 1]))
        fz = clock("graph score + fusion", lambda: graph_service.fuse(
            "precheck", raw_p, graph_service.graph_score(b["user_id"], payee, b["device_id"], b["amount"], ts),
            ps.VERSION) or ps.CAL.predict([raw_p]))
        clock("shap", ps.EXPLAINER.shap_values, x)
        _, band, factors, _, fd, _ = ps.score(user_id=b["user_id"], payee=payee, amount=b["amount"], channel=ch,
                                           app=b["app"], device_id=b["device_id"], user_vpa=b.get("user_vpa"),
                                           ts=ts, record=False, txn_id="untimed")     # untimed: reasons
        clock("category+advice", category_service.classify, "precheck", pd.DataFrame([fd]),
              " collect request" if ch == "collect" else "", 0, None, factors, band, "payment")
        resp = {"risk_score": 0.5, "risk_band": band, "model_version": "bench", "top_factors": []}
        clock("storage", lambda: storage.save_prediction(storage.new_pred_id(), resp, mode="precheck",
                                                         user_id=b["user_id"], payee=payee, features=fd,
                                                         sms_text=f"{ch} payment"))
        return isinstance(fz, dict)

    run("text_only", text_only)
    run("precheck", precheck)
    run("full_context", full_context)

    # edge importance, now computed only when the graph view asks (graph_service.importance_for_txn, LRU cache)
    imp_rows = []
    if has_imp:
        first, again = [], []
        for tid in TXNS[:N]:                               # first request for each transaction: computed
            s0 = time.perf_counter(); graph_service.importance_for_txn(tid); first.append((time.perf_counter() - s0) * 1000)
        for tid in TXNS[:N][-min(N, graph_service.IMPORTANCE_CACHE_SIZE):]:   # still in the cache: served from it
            s0 = time.perf_counter(); graph_service.importance_for_txn(tid); again.append((time.perf_counter() - s0) * 1000)
        imp_rows = [{"edge importance (graph view)": "first request for a transaction", "requests": len(first), "p50 / p95 / p99 ms": p3(first)},
                    {"edge importance (graph view)": "repeated (cached)", "requests": len(again), "p50 / p95 / p99 ms": p3(again)}]

    # 2. end to end through FastAPI (in-process TestClient, no network)
    from fastapi.testclient import TestClient
    import main
    e2e = []
    with TestClient(main.app) as c:
        def go(label, fn):
            cl, sv, fu = [], [], 0
            for i in range(N):
                s = time.perf_counter()
                r = fn(i)
                cl.append((time.perf_counter() - s) * 1000)
                r.raise_for_status()
                sv.append(r.json()["latency_ms"])
                fu += bool((r.json().get("graph_score") or {}).get("fused"))
            e2e.append({"path": label, "client p50 / p95 / p99 ms": p3(cl), "API latency_ms p50 / p95 / p99": p3(sv),
                        "fused with GraphSAGE": f"{fu}/{N}",
                        f"p95 < {TARGET_MS}": "yes" if pct(cl, 95) < TARGET_MS else "no"})
        sms = lambda i: c.post("/api/analyze-sms", json={k: SMS[i % len(SMS)][k] for k in ("sms_text", "sender_header", "user_id")})  # noqa: E731
        txn = lambda i: c.get(f"/api/analyze-txn/{TXNS[i % len(TXNS)]}")  # noqa: E731
        pre = lambda i: c.post("/api/precheck", json=PAYS[i % len(PAYS)])  # noqa: E731
        go("POST /api/analyze-sms", sms)
        go("POST /api/precheck", pre)
        go("GET /api/analyze-txn", txn)
        if has_imp:                                        # importance inline, for transactions section 1 left cached
            cached = TXNS[:N][-min(N, graph_service.IMPORTANCE_CACHE_SIZE):]
            go("GET /api/analyze-txn?importance=true (cached importance)",
               lambda i: c.get(f"/api/analyze-txn/{cached[i % len(cached)]}", params={"importance": "true"}))

    modes = list(times)
    rows = [{"stage": k, **{m: p3(times[m][k]) for m in modes}} for k in STAGES]
    rows.append({"stage": "**sum of stages**", **{m: f"**{p3(totals[m])}**" for m in modes}})
    rows.append({"stage": "checks fused with GraphSAGE", **{m: f"{fused[m]}/{N}" if m != "text_only" else "-" for m in modes}})
    gi = graph_service.graph_info()
    gnn = {"ok": gnn_ok, "error": graph_service.GNN["error"], "prep_s": prep_s, "refresh": gi.get("embedding_refresh_s"),
           "fallbacks": gi.get("fallbacks")}
    return (pd.DataFrame(rows), pd.DataFrame(e2e), has_imp, imp_err, storage.info(), features.info(), load_s, gnn,
            pd.DataFrame(imp_rows))


# ---------------- 3. load test ----------------
def port_in_use():
    import socket
    with socket.socket() as sk:
        return sk.connect_ex(("127.0.0.1", PORT)) == 0


def stop_server(proc):
    """Stops uvicorn AND its worker processes. On Windows terminate() only stops the parent and leaves
    --workers children running (and holding the port), so kill the whole process tree."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
    for _ in range(20):                                    # wait until the port is really free
        if not port_in_use():
            return
        time.sleep(0.5)
    raise RuntimeError(f"port {PORT} still in use after stopping the server")


def start_server(workers, importance):
    """Starts uvicorn and waits until every worker answers /api/precheck (each worker loads its own in-memory
    feature store, ~15 s)."""
    if port_in_use():
        raise RuntimeError(f"port {PORT} is already in use (a server from an earlier run?) - stop it first")
    env = dict(os.environ, STORAGE="memory", PYTHONIOENCODING="utf-8", FEATURE_STORE_PRELOAD="1",
               GRAPH_IMPORTANCE="1" if importance else "0")
    cmd = [sys.executable, "-m", "uvicorn", "main:app", "--port", str(PORT), "--log-level", "warning",
           "--workers", str(workers)]
    proc = subprocess.Popen(cmd, cwd=BACKEND, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    import httpx
    ok, deadline = 0, time.time() + 300
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(proc.stderr.read().decode(errors="replace")[-2000:])
        try:                                               # new connection each time -> any worker may answer
            r = httpx.post(f"http://127.0.0.1:{PORT}/api/precheck", json=PAYS[ok % len(PAYS)], timeout=5)
            ok = ok + 1 if r.status_code == 200 else 0
        except Exception:                                  # noqa: BLE001 - still starting
            ok = 0
        if ok >= 10 * workers:
            return proc
        time.sleep(0.2 if ok else 1.0)
    stop_server(proc)
    raise RuntimeError("server did not become ready in 300 s")


KINDS = ("sms", "txn", "precheck")


async def send(c, i):
    kind = KINDS[i % 3]
    if kind == "sms":
        r = SMS[i % len(SMS)]
        return kind, await c.post("/api/analyze-sms", json={"sms_text": r["sms_text"], "sender_header": r["sender_header"],
                                                            "user_id": r["user_id"]})
    if kind == "txn":
        return kind, await c.get(f"/api/analyze-txn/{TXNS[i % len(TXNS)]}")
    return kind, await c.post("/api/precheck", json=PAYS[i % len(PAYS)])


async def one(c, i):
    s = time.perf_counter()
    try:
        kind, resp = await send(c, i)
    except Exception:                                      # noqa: BLE001
        return None
    if resp.status_code != 200:
        return None
    j = resp.json()
    return kind, (time.perf_counter() - s) * 1000, j.get("latency_ms") or 0, bool((j.get("graph_score") or {}).get("fused"))


def summary(ok, n, wall=None):
    allv = [o[1] for o in ok]
    by = {k: [o[1] for o in ok if o[0] == k] for k in KINDS}
    out = {"requests": n}
    if wall:
        out["req/s"] = f"{len(allv) / wall:.1f}"
    out.update({"errors": n - len(ok), "p50 ms": f"{pct(allv, 50):.0f}", "p95 ms": f"{pct(allv, 95):.0f}",
                "p99 ms": f"{pct(allv, 99):.0f}", "p95 precheck ms": f"{pct(by['precheck'], 95):.0f}",
                "p95 sms ms": f"{pct(by['sms'], 95):.0f}", "p95 txn ms": f"{pct(by['txn'], 95):.0f}",
                "server p95 ms": f"{pct([o[2] for o in ok], 95):.0f}",
                "> 1.5 s": f"{100 * np.mean(np.array(allv) > FAIL_OPEN_MS):.1f}%" if allv else "-",
                "fused": f"{100 * np.mean([o[3] for o in ok if o[0] != 'sms']):.0f}%" if ok else "-",
                f"p95 < {TARGET_MS}": "yes" if pct(allv, 95) < TARGET_MS else "no"})
    return out


async def open_loop(rate, seconds):
    """Requests arrive at random (Poisson) at `rate` per second, whether or not earlier ones are done."""
    import httpx
    rng = np.random.default_rng(rate)
    tasks = []
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=60,
                                 limits=httpx.Limits(max_connections=500, max_keepalive_connections=500)) as c:
        t0, i, nxt = time.perf_counter(), 0, 0.0
        while nxt < seconds:
            await asyncio.sleep(max(0.0, t0 + nxt - time.perf_counter()))
            tasks.append(asyncio.create_task(one(c, i)))
            i += 1
            nxt += rng.exponential(1 / rate)
        out = await asyncio.gather(*tasks)
    return {"offered req/s": rate, **summary([o for o in out if o], len(out))}


async def closed_loop(users, seconds):
    """Each user sends the next check the moment the previous answer arrives."""
    import httpx
    res, done = [], 0
    stop = time.perf_counter() + seconds
    limits = httpx.Limits(max_connections=users + 10, max_keepalive_connections=users + 10)
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=60, limits=limits) as c:
        async def user(u):
            nonlocal done
            i = u
            while time.perf_counter() < stop:
                res.append(await one(c, i))
                done += 1
                i += users
        t0 = time.perf_counter()
        await asyncio.gather(*(user(u) for u in range(users)))
        wall = time.perf_counter() - t0
    return {"users": users, **summary([o for o in res if o], done, wall)}


async def warm_replays(workers):
    """Replays are past days, whose GraphSAGE embeddings a worker prepares in the background on first use (the
    check meanwhile falls back to XGBoost). Send every replayed transaction a few times, so each worker has its
    days ready before the measurement - as a live server has today's graph ready."""
    import httpx
    failed, t0 = 0, time.perf_counter()
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=180) as c:
        for _ in range(workers):
            for i in range(0, len(TXNS), 8):
                out = await asyncio.gather(*(c.get(f"/api/analyze-txn/{t}") for t in TXNS[i:i + 8]),
                                           return_exceptions=True)
                failed += sum(isinstance(o, Exception) or o.status_code != 200 for o in out)
            await asyncio.sleep(3)
    print(f"warm-up ({workers} workers): {time.perf_counter() - t0:.0f} s, {failed} failed requests", flush=True)


def load_tests(importance_options):
    rows, open_rows = [], []
    for imp in importance_options:
        for w in WORKERS:
            proc = start_server(w, imp)
            tag = {"workers": w}
            try:
                asyncio.run(warm_replays(w))          # prepare the replayed days' graphs in every worker
                asyncio.run(closed_loop(4, 3))              # warm-up
                for u in USERS:
                    rows.append({**tag, **asyncio.run(closed_loop(u, SECONDS))})
                    print(rows[-1], flush=True)
                for rate in RATES[w][:2] if QUICK else RATES[w]:
                    open_rows.append({**tag, **asyncio.run(open_loop(rate, SECONDS))})
                    print(open_rows[-1], flush=True)
            finally:
                stop_server(proc)
    return pd.DataFrame(rows), pd.DataFrame(open_rows)


if __name__ == "__main__":
    stages, e2e, has_imp, imp_err, store, fstore, load_s, gnn, imp = stage_breakdown()
    print(md(stages), "\n\n", md(e2e), "\n\n", md(imp) if len(imp) else "", flush=True)
    lt, ol = load_tests([True])                            # demo server settings: importance on request
    import shap, xgboost  # noqa: E401
    from services import graph_service as _gs
    graph_service_cache = _gs.IMPORTANCE_CACHE_SIZE
    try:
        import torch
        torch_v = f"torch {torch.__version__}"
    except Exception:                                      # noqa: BLE001
        torch_v = "torch not installed"
    rep = f"""# Experiment G - latency

Script: `ml/evaluation/latency_test.py`{" (--quick)" if QUICK else ""}. Target from the guide: **p95 < {TARGET_MS} ms** per check.
Run on {date.today():%d %b %Y}, config `{os.environ["UPI_CONFIG"]}` (the backend default; v3 is the demo / paper dataset).

Machine: {platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs, {platform.system()} {platform.release()},
Python {platform.python_version()}, xgboost {xgboost.__version__}, shap {shap.__version__}, {torch_v}.
Storage: {store.get("backend", store)}; feature store: {fstore.get("backend")} (history of {fstore.get("rows")} payments
loaded in {load_s:.1f} s). Neither real MongoDB nor real Redis was available on this machine (no Docker); a real server
adds one network round trip per feature read, feature write and storage write.
GraphSAGE edge importance: {"available on request (GET /api/graph-importance/{id}), measured separately" if has_imp else f"not available ({imp_err})"}.
Live GraphSAGE score (fused into precheck and analyze-txn): {"on" if gnn["ok"] else f"off ({gnn['error']})"}; preparing the
graph embeddings of the {len(set(SERVICE_DAYS))} replayed days (all test days; most already prepared at start-up) took {gnn["prep_s"]:.1f} s once (per day:
{", ".join(str(x) for x in (gnn["refresh"] or [])[:5])} s ...). Pre-payment checks are sent without a timestamp, i.e.
"now", as the Android app sends them; today's graph is prepared at start-up, so they never wait for it.

All times in ms, written as **p50 / p95 / p99**.

## 1. Where the time goes (in-process, one request at a time, {N} requests per path)
Precheck "features" = Redis feature-store read before the payment and write after it, plus the payment features;
"graph score + fusion" = live GraphSAGE score + weighted fusion + calibration (precheck: XGBoost calibration
when the check falls back to XGBoost alone). Full-context "features" is a lookup in the offline feature
table (a replayed test transaction), so only the precheck path shows the cost of live features.

{md(stages)}

## 2. End to end through the API (in-process TestClient, no network, {N} requests per path)
"client" includes FastAPI routing and JSON encoding; "API latency_ms" is the time the route measures itself.
"fused" = checks whose answer used the GraphSAGE score (the rest fell back to XGBoost alone).

{md(e2e)}

### Edge importance for the graph view (in-process, `graph_service.importance_for_txn`, LRU cache of
{graph_service_cache} transactions)
{md(imp) if len(imp) else "Not measured (edge importance not available)."}

## 3. Load test over HTTP ({SECONDS} s per level; a third each of analyze-sms, analyze-txn, precheck)
Client-side latency (includes HTTP and waiting in the queue). "server p95" is the `latency_ms` the API reports,
which does not include queueing. "fused" = share of precheck and txn answers that used the GraphSAGE
score. "> 1.5 s" is the share of checks the Android app would give up on (fail open).
The load generator runs on the same {os.cpu_count()}-CPU machine as the server and takes CPU from it, so these
numbers are pessimistic. Each uvicorn worker keeps its own in-memory feature store.

### 3a. Fixed arrival rate (the capacity question)
{md(ol)}

### 3b. Concurrent users with no pause (stress test)
With no pause, latency grows with users / throughput (Little's law), so this shows the saturation point, not
normal use. A realistic Locust test with think time is in `docs/results_load.md`.

{md(lt)}

## 4. Earlier runs on the same machine
- **10 Dec 2026, with the fusion, before edge importance moved to its own route:** stage-sum p95 7.7 / 11.1 /
  19.7 ms (text / precheck / full context without importance); graph evidence with importance inline p95 149 ms.
- **10 Dec 2026, before the live GraphSAGE fusion was merged:** stage-sum p95 9.2 / 12.0 / 16.1 ms (text /
  precheck / full context); graph evidence with edge importance p95 263 ms; one HTTP user p95 32 ms.
- **27 Oct 2026 (v2, before indexed graph evidence and before /api/precheck):** stage sum p95 14.7 ms text-only,
  36.7 ms full context; graph evidence ~15 ms; one user over HTTP p95 39 ms.
- **Before the array fix (27 Oct 2026, `--quick`, 1 worker):** the models were called with a 1-row pandas
  DataFrame and `n_jobs=-1`: stage sum 31.2 / 98.7 ms (text / full); one user over HTTP p95 117 ms. Passing a
  float32 array and `n_jobs=1` (`ml_service.as_array`, `category_service`) gives bit-identical scores and SHAP
  values on the whole test period.
"""
    (ROOT / "docs" / "results_latency.md").write_text(rep, encoding="utf-8")
    print(rep)
