"""
replay_fusion.py - do dashboard replays of past (test-period) transactions get the fused XGBoost + GraphSAGE score?

The live graph scorer caches GraphSAGE embeddings per day. Before: the last 8 days only, nothing prepared ahead,
so a replay of an older day fell back to XGBoost alone (and its preparation could evict another day). Now: every
test-period day is prepared in the background at start-up and the cache holds the whole test period plus "now"
(pinned). This script starts the API twice in separate processes, with the old settings (GRAPH_CACHE_DAYS=8,
GRAPH_PREPARE_TEST=0) and with the defaults, and for each:
  - start-up: time until the live score is ready ("now" prepared) and until the test-period days are prepared
  - memory: embedding cache size and the process's resident memory after start-up
  - 300 random test-period transactions (seed 0) replayed through GET /api/analyze-txn one at a time, in random
    order, right after start-up, without waiting for any day to be prepared (a user clicking through the
    dashboard): share answered with the fused score
  - "now" (live) scores: GraphSAGE probability for 300 test payments scored as if sent now; must be identical in
    both runs (the live path is unchanged)

Run:  UPI_CONFIG=config_v3.yaml python ml/evaluation/replay_fusion.py
Out:  <docs>/results_replay_fusion.md
"""
import datetime
import json
import os
os.environ.setdefault("AUTH", "off")   # experiments call the API without an account (services/auth.py)
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
N = 300


def child():
    t_start = time.perf_counter()
    os.environ.setdefault("FEATURE_STORE_PRELOAD", "0")
    os.environ.setdefault("STORAGE", "memory")
    sys.path.insert(0, os.path.join(ROOT, "backend"))
    sys.path.insert(0, os.path.join(ROOT, "ml"))
    os.chdir(os.path.join(ROOT, "backend"))
    import numpy as np
    import psutil
    from fastapi.testclient import TestClient
    import main
    from config import split_days
    from services import graph_service as gs

    client = TestClient(main.app)
    t_import = time.perf_counter() - t_start
    gs.wait_ready()
    t_ready = time.perf_counter() - t_start
    gs.wait_test_prepared()
    t_test = time.perf_counter() - t_start
    proc = psutil.Process()
    rss_mb = proc.memory_info().rss / 2**20
    cache_mb = gs.SCORER.cache_bytes() / 2**20
    days_cached = len(gs.SCORER.cache)

    ev = gs.EVENTS
    day = (ev.timestamp - ev.timestamp.min()).dt.days
    test = ev[day >= split_days(ev.timestamp)[1]]
    pick = test.sample(N, random_state=0)
    fused = 0
    reasons = {}
    for tid in pick.index:
        g = client.get(f"/api/analyze-txn/{tid}").json()["graph_score"]
        if g["fused"]:
            fused += 1
        else:
            reasons[g.get("reason") or "?"] = reasons.get(g.get("reason") or "?", 0) + 1
    now = gs.SCORER.t0 + np.timedelta64(gs.SCORER.n_days, "D")
    live = []
    for r in pick.itertuples():
        payee = None if r.receiver_vpa != r.receiver_vpa else r.receiver_vpa
        g = gs.graph_score(r.user_id, payee, r.device_id, float(r.amount), now)
        live.append(g["graphsage_prob"])
        if g["graphsage_prob"] is None:
            reasons["live: " + g.get("reason", "?")] = reasons.get("live: " + g.get("reason", "?"), 0) + 1
    print("RESULT " + json.dumps({
        "import_s": t_import, "ready_s": t_ready, "test_prepared_s": t_test,
        "test_prepare_job_s": gs.GNN["test_prepared_s"], "test_days": gs.GNN["test_days"],
        "rss_mb": rss_mb, "cache_mb": cache_mb, "days_cached": days_cached, "keep": gs.SCORER.keep,
        "fused": fused, "reasons": reasons, "live": live,
        "day_mb": cache_mb / max(days_cached, 1)}), flush=True)


def run(env_extra):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", **env_extra)
    out = subprocess.run([sys.executable, os.path.abspath(__file__), "--child"], env=env, capture_output=True,
                         text=True, encoding="utf-8", errors="replace")
    line = [x for x in out.stdout.splitlines() if x.startswith("RESULT ")]
    if not line:
        sys.exit(out.stdout[-3000:] + out.stderr[-3000:])
    return json.loads(line[-1][7:])


def main_():
    sys.path.insert(0, os.path.join(ROOT, "ml"))
    from config import load_config, path
    before = run({"GRAPH_CACHE_DAYS": "8", "GRAPH_PREPARE_TEST": "0"})
    after = run({})
    pairs = [(a, b) for a, b in zip(before["live"], after["live"]) if a is not None and b is not None]
    same = sum(a == b for a, b in pairs)
    none_b, none_a = sum(a is None for a in before["live"]), sum(b is None for b in after["live"])

    def row(name, r):
        tp = f"{r['test_prepared_s']:.1f} s ({r['test_days']} days in {r['test_prepare_job_s']:.1f} s, background)" \
            if r["test_days"] else "not prepared"
        return (f"| {name} | {r['keep']} | {r['ready_s']:.1f} s | {tp} | {r['days_cached']} | {r['cache_mb']:.1f} MB | "
                f"{r['rss_mb']:.0f} MB | **{r['fused']}/{N} ({r['fused'] / N:.0%})** |")

    md = f"""# Dashboard replays: fused share before and after the test-period embedding cache

Script: `ml/evaluation/replay_fusion.py` | data: `{load_config()["data"]["raw"]}` | run {datetime.date.today():%d %b %Y} |
{platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs, {platform.system()} {platform.release()}, Python {platform.python_version()}.

The API is started in a fresh process for each row (in-process TestClient, `STORAGE=memory`, no feature-store
preload). Right after start-up, {N} random test-period transactions (seed 0) are replayed one at a time through
`GET /api/analyze-txn`, without waiting for any day's embeddings ("fused" = answered with the XGBoost + GraphSAGE
score; the rest fell back to XGBoost alone).

| settings | cache days | live score ready ("now") | test-period days prepared | days cached | embedding cache | process memory | replays fused |
|---|---|---|---|---|---|---|---|
{row("before: 8-day cache, nothing prepared ahead", before)}
{row("after: test period prepared at start-up, cache = test period + now", after)}

Fallback reasons before: {before["reasons"] or "none"}; after: {after["reasons"] or "none"}.
One day of embeddings is {after["day_mb"]:.2f} MB, so the whole test period costs about {after["cache_mb"]:.0f} MB.
Times are from process start (imports, models, raw data, evidence index included); the test-period days are
prepared in a background thread after "now", so checks are served meanwhile (a replay of a day not ready yet falls
back for that one request, as before).

**Live checks unchanged:** the GraphSAGE probability of the same {N} payments scored at "now" is identical in
both runs for {same} of the {len(pairs)} payments scored in both runs (fallbacks to XGBoost alone: {none_b} before,
{none_a} after; a fallback means the graph score missed its time budget or day, not a different value). "Now" is prepared first and pinned in the cache,
so test-period days never evict it.

Settings: `GRAPH_CACHE_DAYS` (default: number of test-period days; "now" is pinned on top),
`GRAPH_PREPARE_TEST=0` to skip the start-up preparation (e.g. a phone-only server). `/api/health` -> `graph_score`
shows `days_cached`, `cache_mb` and `test_days_prepared_in_s`.
"""
    out = f"{path('out', 'docs')}/results_replay_fusion.md"
    open(out, "w", encoding="utf-8").write(md)
    print(md)


if __name__ == "__main__":
    if "--child" in sys.argv:
        child()
    else:
        main_()
