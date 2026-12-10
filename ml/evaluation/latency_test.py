"""
latency_test.py - Experiment G: is a check fast enough to warn before the user pays? Target: p95 < 200 ms.

  1. Stage breakdown (in-process, one request at a time): parse, features, XGBoost, SHAP, fraud type +
     advice, graph evidence, storage - for both API modes, so we know where the time goes.
  2. Load test over HTTP: starts its own uvicorn on port 8765 (STORAGE=memory, so it needs no MongoDB),
     then 1 / 10 / 50 / 100 concurrent users each send requests back to back (half /api/analyze-sms with a
     test-period SMS, half /api/analyze-txn). Run with 1 and with 4 uvicorn worker processes.
     Latency is measured at the client, so it includes HTTP and queueing.

The machine, Python version and storage backend are written into the report; numbers from a laptop are
a lower bound on what a real server gives, not a production claim.

Run from the repo root:  python ml/evaluation/latency_test.py [--quick]     -> docs/results_latency.md
"""
import asyncio
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
PORT = int(os.environ.get("LATENCY_PORT", 8765))
QUICK = "--quick" in sys.argv
USERS = [1, 10, 50] if QUICK else [1, 10, 50, 100]
WORKERS = [1] if QUICK else [1, 4]
SECONDS = 8 if QUICK else 15                      # per load level
RATES = {1: [10, 20, 30, 40], 4: [20, 40, 60, 80]}  # open-loop arrival rates (req/s) per worker count
TARGET_MS = 200

os.environ["STORAGE"] = "memory"
os.environ.setdefault("HASH_SALT", "latency-test-salt")
os.environ.setdefault("UPI_CONFIG", "config.yaml")   # scripts default to v2; the backend alone defaults to v3
sys.path.insert(0, str(BACKEND))


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


# ---------------- inputs: test-period SMS and transactions ----------------
raw = pd.read_csv(ROOT / "data" / "raw" / "upi_v2.csv", parse_dates=["timestamp"])
test = raw[raw.timestamp >= raw.timestamp.min() + pd.Timedelta(days=75)]
rng = np.random.default_rng(0)
SMS = test.sample(n=300, random_state=1)[["sms_text", "sender_header", "user_id"]].to_dict("records")
TXNS = test.sample(n=300, random_state=2).txn_id.tolist()


# ---------------- 1. stage breakdown ----------------
def stage_breakdown(n=300):
    import services.storage as storage
    from services import category_service, graph_service
    from services.ml_service import SERVICE
    from services.sms_parser import parse_sms

    t = {k: [] for k in ["parse", "features", "xgboost", "shap", "category+advice", "graph evidence", "storage"]}
    tot = {"text_only": [], "full_context": []}

    def clock(key, fn, *a):
        s = time.perf_counter()
        out = fn(*a)
        t[key].append((time.perf_counter() - s) * 1000)
        return out

    for i in range(n):                                     # text-only path, as in /api/analyze-sms
        r = SMS[i % len(SMS)]
        p = clock("parse", parse_sms, r["sms_text"])
        X = clock("features", SERVICE.text_features, r["sms_text"], p)
        prob = clock("xgboost", lambda: SERVICE.text["model"].predict_proba(X)[0, 1])
        clock("shap", SERVICE._shap, "text", X)
        _, factors, _, band, _ = SERVICE._explain("text", X)            # untimed: gives the reasons for the next stage
        clock("category+advice", category_service.classify, "text", X, r["sms_text"], p.contains_url_or_phone,
              r["sender_header"], factors, band, p.txn_type)
        resp = {"risk_score": float(prob), "risk_band": band, "model_version": "bench", "top_factors": []}
        clock("storage", lambda: storage.save_prediction(storage.new_pred_id(), resp, mode="text_only",
                                                         user_id=r["user_id"], payee=p.vpa, features=X.iloc[0].to_dict(),
                                                         sms_text=r["sms_text"]))
        tot["text_only"].append(sum(t[k][-1] for k in t if k != "graph evidence"))
    text_rows = {k: list(v) for k, v in t.items()}
    t = {k: [] for k in t}
    for i in range(n):                                     # full-context path, as in /api/analyze-txn
        tid = TXNS[i % len(TXNS)]
        X = clock("features", lambda: SERVICE.feat.loc[[tid], SERVICE.full["features"]])
        r = SERVICE.raw.loc[tid]
        p = clock("parse", parse_sms, r.sms_text)
        clock("xgboost", lambda: SERVICE.full["model"].predict_proba(X)[0, 1])
        clock("shap", SERVICE._shap, "full", X)
        _, factors, _, band, _ = SERVICE._explain("full", X)            # untimed
        clock("category+advice", category_service.classify, "full", SERVICE.feat.loc[[tid]], r.sms_text,
              p.contains_url_or_phone, r.sender_header, factors, band, p.txn_type)
        clock("graph evidence", graph_service.evidence_for_txn, tid)
        resp = {"risk_score": 0.5, "risk_band": band, "model_version": "bench", "top_factors": []}
        clock("storage", lambda: storage.save_prediction(storage.new_pred_id(), resp, mode="full_context",
                                                         user_id=r.user_id, payee=r.receiver_vpa if isinstance(r.receiver_vpa, str) else None,
                                                         features=X.iloc[0].to_dict(), sms_text=r.sms_text, txn_id=tid))
        tot["full_context"].append(sum(t[k][-1] for k in t))
    rows = []
    for k in t:
        for mode, d in (("text_only", text_rows[k]), ("full_context", t[k])):
            if d:
                rows.append({"stage": k, "mode": mode, "mean ms": f"{np.mean(d):.2f}", "p95 ms": f"{pct(d, 95):.2f}"})
    df = pd.DataFrame(rows).pivot(index="stage", columns="mode", values=["mean ms", "p95 ms"])
    df.columns = [f"{m} {s}" for s, m in df.columns]
    df = df.reindex(list(t)).reset_index().fillna("-")
    df = df[["stage", "text_only mean ms", "text_only p95 ms", "full_context mean ms", "full_context p95 ms"]]
    note = (f"Sum of the stages per request - text-only: mean {np.mean(tot['text_only']):.1f} ms, "
            f"p95 {pct(tot['text_only'], 95):.1f} ms; full-context: mean {np.mean(tot['full_context']):.1f} ms, "
            f"p95 {pct(tot['full_context'], 95):.1f} ms.")
    return df, note, graph_service.HAS_IMPORTANCE, graph_service.IMPORTANCE_ERROR, storage.info()


# ---------------- 2. load test ----------------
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


def start_server(workers):
    if port_in_use():
        raise RuntimeError(f"port {PORT} is already in use (a server from an earlier run?) - stop it first")
    env = dict(os.environ, STORAGE="memory", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "-m", "uvicorn", "main:app", "--port", str(PORT), "--log-level", "warning",
           "--workers", str(workers)]
    proc = subprocess.Popen(cmd, cwd=BACKEND, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    import httpx
    for _ in range(240):
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/api/health", timeout=2).json().get("models_loaded"):
                return proc
        except Exception:                                  # noqa: BLE001 - still starting
            pass
        if proc.poll() is not None:
            raise RuntimeError(proc.stderr.read().decode(errors="replace")[-2000:])
        time.sleep(0.5)
    stop_server(proc)
    raise RuntimeError("server did not start in 120 s")


async def one(c, i):
    """One check (even i: pasted SMS, odd i: replayed transaction). Returns (kind, client ms, server ms) or None."""
    kind = "sms" if i % 2 == 0 else "txn"
    s = time.perf_counter()
    try:
        if kind == "sms":
            r = SMS[i % len(SMS)]
            resp = await c.post("/api/analyze-sms", json={"sms_text": r["sms_text"], "sender_header": r["sender_header"],
                                                          "user_id": r["user_id"]})
        else:
            resp = await c.get(f"/api/analyze-txn/{TXNS[i % len(TXNS)]}")
    except Exception:                                      # noqa: BLE001
        return None
    if resp.status_code != 200:
        return None
    return kind, (time.perf_counter() - s) * 1000, resp.json().get("latency_ms") or 0


async def open_loop(rate, seconds):
    """Requests arrive at random (Poisson) at `rate` per second, whether or not earlier ones are done -
    like many phones each sending a check now and then."""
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
    ok = [o for o in out if o]
    allv = [o[1] for o in ok]
    return {"offered req/s": rate, "requests": len(out), "errors": len(out) - len(ok),
            "p50 ms": f"{pct(allv, 50):.0f}", "p95 ms": f"{pct(allv, 95):.0f}", "p99 ms": f"{pct(allv, 99):.0f}",
            "server p95 ms": f"{pct([o[2] for o in ok], 95):.0f}",
            f"p95 < {TARGET_MS}": "yes" if pct(allv, 95) < TARGET_MS else "no"}


async def load(users, seconds):
    import httpx
    lat, server_ms, errors, done = {"sms": [], "txn": []}, [], 0, 0
    stop = time.perf_counter() + seconds
    limits = httpx.Limits(max_connections=users + 10, max_keepalive_connections=users + 10)
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=60, limits=limits) as c:
        async def user(u):
            nonlocal errors, done
            i = u
            while time.perf_counter() < stop:
                kind = "sms" if i % 2 == 0 else "txn"
                s = time.perf_counter()
                try:
                    if kind == "sms":
                        r = SMS[i % len(SMS)]
                        resp = await c.post("/api/analyze-sms", json={"sms_text": r["sms_text"],
                                                                      "sender_header": r["sender_header"],
                                                                      "user_id": r["user_id"]})
                    else:
                        resp = await c.get(f"/api/analyze-txn/{TXNS[i % len(TXNS)]}")
                    ms = (time.perf_counter() - s) * 1000
                    if resp.status_code == 200:
                        lat[kind].append(ms)
                        server_ms.append(resp.json().get("latency_ms") or 0)
                    else:
                        errors += 1
                except Exception:                          # noqa: BLE001
                    errors += 1
                done += 1
                i += users
        t0 = time.perf_counter()
        await asyncio.gather(*(user(u) for u in range(users)))
        wall = time.perf_counter() - t0
    allv = lat["sms"] + lat["txn"]
    return {"users": users, "requests": done, "req/s": f"{len(allv) / wall:.1f}", "errors": errors,
            "p50 ms": f"{pct(allv, 50):.0f}", "p95 ms": f"{pct(allv, 95):.0f}", "p99 ms": f"{pct(allv, 99):.0f}",
            "p95 sms ms": f"{pct(lat['sms'], 95):.0f}", "p95 txn ms": f"{pct(lat['txn'], 95):.0f}",
            "server p95 ms": f"{pct(server_ms, 95):.0f}",
            f"p95 < {TARGET_MS}": "yes" if pct(allv, 95) < TARGET_MS else "no"}


def load_tests():
    rows, open_rows = [], []
    for w in WORKERS:
        proc = start_server(w)
        try:
            asyncio.run(load(4, 3))                         # warm-up (each worker loads models lazily)
            for u in USERS:
                r = asyncio.run(load(u, SECONDS))
                rows.append({"workers": w, **r})
                print(rows[-1], flush=True)
            for rate in RATES[w][:2] if QUICK else RATES[w]:
                r = asyncio.run(open_loop(rate, SECONDS))
                open_rows.append({"workers": w, **r})
                print(open_rows[-1], flush=True)
        finally:
            stop_server(proc)
    return pd.DataFrame(rows), pd.DataFrame(open_rows)


if __name__ == "__main__":
    stages, note, has_imp, imp_err, store = stage_breakdown()
    print(md(stages), "\n", note, flush=True)
    lt, ol = load_tests()
    import shap, xgboost  # noqa: E401
    rep = f"""# Experiment G - latency

Script: `ml/evaluation/latency_test.py`{" (--quick)" if QUICK else ""}. Target from the guide: **p95 < {TARGET_MS} ms** per check.

Machine: {platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs, {platform.system()} {platform.release()},
Python {platform.python_version()}, xgboost {xgboost.__version__}, shap {shap.__version__}.
Storage: {store.get("backend", store)} (MongoDB was not available on this machine; a real MongoDB adds a network
round trip per write). GraphSAGE edge importance in graph evidence: {"on" if has_imp else f"off ({imp_err})"}.

## 1. Where the time goes (one request at a time, 300 requests per mode)
{md(stages)}

{note}

**Before the fix (same machine, 27 Oct 2026, `--quick`, 1 worker).** The models were called with a 1-row pandas
DataFrame and `n_jobs=-1`: XGBoost 7.7 / 14.6 ms, SHAP 11.4 / 19.1 ms, graph evidence 42.6 ms (text / full);
stage sum 31.2 / 98.7 ms; one user over HTTP p95 117 ms at 12.5 req/s. Passing a float32 array and
`n_jobs=1` (`ml_service.as_array`, `category_service`) gives bit-identical scores and SHAP values on the whole
test period and cuts single-check p95 to the numbers above.

## 2. Load test over HTTP ({SECONDS} s per level, half analyze-sms, half analyze-txn)
Client-side latency (includes HTTP and waiting in the queue). "server p95" is the `latency_ms` the API itself
reports, which does not include queueing. The load generator runs on the same {os.cpu_count()}-CPU machine as the
server and takes CPU from it, so these numbers are pessimistic.

### 2a. Fixed arrival rate (the capacity question)
Checks arrive at random at a fixed rate, as they would from many phones.

{md(ol)}

### 2b. Concurrent users with no pause (stress test)
Each user sends the next check the moment the previous answer arrives. With no pause, latency grows with
users / throughput (Little's law), so this shows the saturation point, not normal use.

{md(lt)}
"""
    (ROOT / "docs" / "results_latency.md").write_text(rep, encoding="utf-8")
    print(rep)
