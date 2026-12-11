"""
load_test.py - runs the Locust load test (ml/evaluation/locustfile.py) at 10, 50 and 100 users against a fresh
backend for each level, with 1 and 4 uvicorn workers, and writes docs/results_load.md + docs/images/load_test.png.

The backend runs with STORAGE=memory and the in-memory feature store (no MongoDB / Redis needed) on port 8766, on
the backend's default dataset (config_v3.yaml). Locust is called as a separate program, so it can live in its own
environment:  set LOCUST to its path (default: "locust" on PATH).

    python ml/evaluation/load_test.py [--minutes 3] [--users 10,50,100] [--workers 1,4]
    python ml/evaluation/load_test.py --from-json        (rebuild the report from docs/load_runs/*.json)
"""
import argparse
import json
import os
os.environ.setdefault("AUTH", "off")   # experiments call the API without an account (services/auth.py)
import platform
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
OUT = ROOT / "docs" / "load_runs"
PORT = int(os.environ.get("LOAD_PORT", 8766))
TARGET_MS = 200


def port_in_use():
    import socket
    with socket.socket() as sk:
        return sk.connect_ex(("127.0.0.1", PORT)) == 0


def stop(proc):
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        proc.terminate()
    proc.wait(timeout=30)
    for _ in range(40):
        if not port_in_use():
            return
        time.sleep(0.5)


def start(workers):
    """Starts the backend and waits until every worker answers /api/precheck (each loads its own feature store)."""
    import httpx
    if port_in_use():
        raise RuntimeError(f"port {PORT} is in use")
    env = dict(os.environ, STORAGE="memory", PYTHONIOENCODING="utf-8", HASH_SALT="load-test-salt")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", str(PORT), "--log-level",
                             "warning", "--workers", str(workers)], cwd=BACKEND, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    body = {"user_id": "U0465", "payee_vpa": "jiomart@icici", "amount": 359.33, "channel": "qr", "record": False}
    ok, deadline = 0, time.time() + 300
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(proc.stderr.read().decode(errors="replace")[-2000:])
        try:
            ok = ok + 1 if httpx.post(f"http://127.0.0.1:{PORT}/api/precheck", json=body, timeout=5).status_code == 200 else 0
        except Exception:                                  # noqa: BLE001 - still starting
            ok = 0
        if ok >= 10 * workers:
            return proc
        time.sleep(0.2 if ok else 1.0)
    stop(proc)
    raise RuntimeError("backend did not become ready in 300 s")


def run_level(workers, users, minutes):
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"w{workers}_u{users}"
    summary = OUT / f"{tag}.json"
    proc = start(workers)
    try:
        env = dict(os.environ, LOAD_SUMMARY=str(summary))
        cmd = [os.environ.get("LOCUST", "locust"), "-f", str(ROOT / "ml" / "evaluation" / "locustfile.py"),
               "--headless", "-u", str(users), "-r", str(min(users, 10)), "-t", f"{round(minutes * 60)}s",
               "--reset-stats", "--host", f"http://127.0.0.1:{PORT}", "--only-summary", "--loglevel", "WARNING"]
        subprocess.run(cmd, env=env, cwd=ROOT, check=False, timeout=minutes * 60 + 180)
    finally:
        stop(proc)
    return json.loads(summary.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--users", default="10,50,100")
    ap.add_argument("--workers", default="1,4")
    ap.add_argument("--from-json", action="store_true", help="no new runs: rebuild the report from saved summaries")
    a = ap.parse_args()
    users = [int(u) for u in a.users.split(",")]
    workers = [int(w) for w in a.workers.split(",")]

    rows = []
    for w in workers:
        for u in users:
            s = (json.loads((OUT / f"w{w}_u{u}.json").read_text(encoding="utf-8")) if a.from_json
                 else run_level(w, u, a.minutes))
            t, fo = s["total"], s["fail_open"]
            pre = s["by_name"].get("/api/precheck", {})
            sms = s["by_name"].get("/api/analyze-sms", {})
            rows.append({"workers": w, "users": u, "requests": t["requests"], "req/s": round(t["rps"], 1),
                         "errors": f"{100 * t['failures'] / max(t['requests'], 1):.2f}%",
                         "p50": round(t["p50"]), "p95": round(t["p95"]), "p99": round(t["p99"]), "max": round(t["max"]),
                         "precheck p95": round(pre.get("p95") or 0), "sms p95": round(sms.get("p95") or 0),
                         "fail-open (> 1.5 s or error)": f"{100 * fo['over_1500ms_or_error'] / max(fo['checks'], 1):.2f}%",
                         "precheck fused": (f"{100 * s['graphsage_fused']['fused'] / max(s['graphsage_fused']['precheck_answers'], 1):.0f}%"
                                            if "graphsage_fused" in s else "-"),
                         f"p95 < {TARGET_MS}": "yes" if t["p95"] < TARGET_MS else "no"})
            print(rows[-1], flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    styles = {"p50": ":", "p95": "-", "p99": "--"}
    colors = {1: "#1f77b4", 4: "#d62728"}
    for w in workers:
        rs = [r for r in rows if r["workers"] == w]
        for q, ls in styles.items():
            ax1.plot([r["users"] for r in rs], [r[q] for r in rs], ls, marker="o", color=colors.get(w, "k"),
                     label=f"{w} worker{'s' if w > 1 else ''}, {q}")
        ax2.plot([r["users"] for r in rs], [r["req/s"] for r in rs], marker="o", color=colors.get(w, "k"),
                 label=f"{w} worker{'s' if w > 1 else ''}")
    ax1.axhline(TARGET_MS, color="grey", lw=1)
    ax1.text(users[-1], TARGET_MS * 1.1, "200 ms target", ha="right", color="grey", fontsize=8)
    ax1.axhline(1500, color="grey", lw=1, ls="-.")
    ax1.text(users[-1], 1500 * 1.1, "1.5 s app fail-open", ha="right", color="grey", fontsize=8)
    ax1.set_yscale("log")
    ax1.set_xlabel("simulated phone users (1-2 s pause between checks)")
    ax1.set_ylabel("response time (ms, log scale)")
    ax1.set_title("Latency per check")
    ax1.legend(fontsize=7, loc="lower right")
    ax2.set_xlabel("simulated phone users")
    ax2.set_ylabel("checks per second")
    ax2.set_title("Throughput")
    ax2.legend(fontsize=8)
    for ax in (ax1, ax2):
        ax.set_xticks(users)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    img = ROOT / "docs" / "images" / "load_test.png"
    fig.savefig(img, dpi=150)

    import pandas as pd
    df = pd.DataFrame(rows)
    table = "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] +
                      ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])
    rep = f"""# Load test with Locust (10 / 50 / 100 users)

Script: `ml/evaluation/load_test.py` (runs `ml/evaluation/locustfile.py`). Run on {date.today():%d %b %Y},
config `config_v3.yaml` (backend default), {a.minutes:g} min per level after all users have started.
Machine: {platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs, {platform.system()} {platform.release()},
Python {platform.python_version()}. Backend: uvicorn on the same laptop, `STORAGE=memory`, in-memory feature store
(fakeredis), a fresh server per level. Locust runs on the same machine and takes CPU from the server.

**Workload.** Each user is one phone: it waits 1-2 s, then sends a check. 80% are `POST /api/precheck` for a real
test-period v3 payment (known payer and payee, its amount, app and device) sent as a payment link, QR code or collect
request, without a timestamp ("now", as the Android app sends it); 20% are `POST /api/analyze-sms` with a
test-period SMS. The pre-payment check includes the live GraphSAGE score fused with XGBoost ("precheck fused" =
share of answers that used it; the rest fell back to XGBoost alone). So 10 / 50 / 100 users offer about 7 / 33 / 67
checks per second - far more than one phone user would ever send, which is the point of the test.

All times in ms, measured by Locust at the client (they include HTTP and queueing). "fail-open" is the share of
checks that took longer than the Android app's 1.5 s timeout or failed, i.e. where the app would show
"Couldn't verify this payment" and let the user continue.

{table}

![Load test](images/load_test.png)

Raw Locust summaries: `docs/load_runs/*.json`.
Real MongoDB / Redis: not run - Docker is not installed on this laptop, so the comparison at 50 users on real servers is still open.
"""
    (ROOT / "docs" / "results_load.md").write_text(rep, encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
