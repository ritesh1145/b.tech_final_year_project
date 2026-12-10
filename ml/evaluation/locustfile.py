"""
locustfile.py - load test of the pre-payment check with Locust (guide, Phase 10: 10 / 50 / 100 users).

Each simulated phone user, with a pause of 1-2 s between checks:
  - 80%: POST /api/precheck for a real test-period payment of the v3 data (known payer, payee, amount, app,
         device), sent as a payment link, a QR code or a collect request, without a timestamp ("now"), as the
         Android app sends it;
  - 20%: POST /api/analyze-sms with a test-period SMS (what the app does when a bank SMS arrives).
A response that is not 200 counts as a failure. Every response time is also checked against the Android app's
1.5 s fail-open timeout. When the test stops, a JSON summary is written to $LOAD_SUMMARY (if set).

Needs only the standard library and locust (pip install locust). Run it with the runner, which starts the
backend and writes docs/results_load.md:   python ml/evaluation/load_test.py
or by hand against a running backend:
    locust -f ml/evaluation/locustfile.py --headless -u 50 -r 10 -t 3m --host http://127.0.0.1:8000
"""
import csv
import json
import os
import random
from datetime import datetime, timedelta
from pathlib import Path

from locust import HttpUser, between, events, task

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("LOAD_DATA", ROOT / "data" / "raw" / "upi_v3.csv"))
TEST_DAYS = int(os.environ.get("LOAD_TEST_DAYS", 30))   # v3: the last 30 of 180 days are the test period
FAIL_OPEN_MS = 1500                                      # android/.../Api.kt gives up after 1.5 s
CHANNELS = ["link", "qr", "collect"]


def _load():
    with open(DATA, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    ts = [datetime.fromisoformat(r["timestamp"]) for r in rows]
    start = max(ts) - timedelta(days=TEST_DAYS)
    pays, sms = [], []
    for r, t in zip(rows, ts):
        if t < start:
            continue
        if r["sms_text"]:
            sms.append({"sms_text": r["sms_text"], "sender_header": r["sender_header"] or None, "user_id": r["user_id"]})
        if r["receiver_vpa"] and r.get("txn_type", "debit") in ("debit", "collect"):
            ch = r.get("channel") if r.get("channel") in CHANNELS else None
            pays.append({"user_id": r["user_id"], "payee_vpa": r["receiver_vpa"], "amount": float(r["amount"]),
                         "app": r["app"], "device_id": r["device_id"], "user_vpa": r.get("user_vpa") or None,
                         "channel": ch})
    return pays, sms


PAYS, SMS = _load()
SLOW = {"n": 0, "slow": 0, "by_name": {}, "precheck_ok": 0, "fused": 0}


@events.request.add_listener
def _count(name, response_time, exception, **_):
    SLOW["n"] += 1
    d = SLOW["by_name"].setdefault(name, [0, 0])
    d[0] += 1
    if exception is not None or response_time > FAIL_OPEN_MS:     # an error or a timeout both make the app fail open
        SLOW["slow"] += 1
        d[1] += 1


@events.quitting.add_listener
def _summary(environment, **_):
    out = os.environ.get("LOAD_SUMMARY")
    if not out:
        return
    st = environment.stats
    def entry(s):
        return {"requests": s.num_requests, "failures": s.num_failures, "rps": s.total_rps,
                "p50": s.get_response_time_percentile(0.50), "p95": s.get_response_time_percentile(0.95),
                "p99": s.get_response_time_percentile(0.99), "max": s.max_response_time, "mean": s.avg_response_time}
    res = {"total": entry(st.total), "by_name": {k[0]: entry(v) for k, v in st.entries.items()},
           "fail_open": {"checks": SLOW["n"], "over_1500ms_or_error": SLOW["slow"],
                         "by_name": {k: {"checks": v[0], "over_1500ms_or_error": v[1]} for k, v in SLOW["by_name"].items()}},
           "graphsage_fused": {"precheck_answers": SLOW["precheck_ok"], "fused": SLOW["fused"]},
           "users": environment.parsed_options.num_users if environment.parsed_options else None}
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")


class PhoneUser(HttpUser):
    wait_time = between(1, 2)

    @task(8)
    def precheck(self):
        p = dict(random.choice(PAYS))
        p["channel"] = p["channel"] or random.choice(CHANNELS)
        with self.client.post("/api/precheck", json=p, name="/api/precheck", catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
            else:
                SLOW["precheck_ok"] += 1
                SLOW["fused"] += bool((r.json().get("graph_score") or {}).get("fused"))

    @task(2)
    def sms(self):
        with self.client.post("/api/analyze-sms", json=random.choice(SMS), name="/api/analyze-sms",
                              catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
