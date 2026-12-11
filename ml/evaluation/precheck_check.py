"""
precheck_check.py - end-to-end check of POST /api/precheck against the offline pipeline.

1. Loads the dataset history up to the start of the test period into the live feature store.
2. Sends every test-period PAYMENT through the real FastAPI endpoint, in time order, with its original
   timestamp, payer, payee, amount, app, device (and channel / payer VPA on v3). Other rows (phishing SMS,
   incoming credits) are added to the feature store directly, so its state follows the data exactly.
3. For each check compares (a) the feature snapshot the API stored with the offline features,
   (b) the live GraphSAGE probability the API used with the offline GraphSAGE prediction (gnn_preds.csv), and
   (c) the API's risk score with the trained model + calibrator applied to the offline features - fused with the
       GraphSAGE score as in fusion_precheck.joblib when the API fused it.
   The graph embeddings for each day are prepared before that day's first check (in the live API a background
   thread does this once a day), so every check can use the graph score; a fallback is counted as a failure.
Also reports the server-side latency of the checks (latency_ms, includes the graph score and storage).

Run from the repo root (in-memory MongoDB and Redis are used if no servers are running):
    python ml/evaluation/precheck_check.py              UPI_CONFIG=config_v3.yaml python ml/evaluation/precheck_check.py
Writes <docs>/results_precheck_check.md.
"""
import os
os.environ.setdefault("AUTH", "off")   # experiments call the API without an account (services/auth.py)
import sys
import time

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("FEATURE_STORE_PRELOAD", "0")       # this script loads the history itself
os.environ.setdefault("STORAGE", "memory")
os.environ.setdefault("UPI_CONFIG", "config.yaml")   # scripts default to v2; the backend alone defaults to v3
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, os.path.join(ROOT, "ml"))
os.chdir(os.path.join(ROOT, "backend"))

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from config import load_config, path, split_label, split_masks  # noqa: E402
from services import features, graph_service, storage  # noqa: E402
from live_features import rows  # noqa: E402

TOL = 1e-6


def main_():
    raw = pd.read_csv(path("data", "raw"), parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    off = pd.read_csv(path("data", "features"), parse_dates=["timestamp"]).set_index("txn_id")
    bundle = joblib.load(os.path.join(path("out", "models"), "xgb_precheck.joblib"))
    feats, model, cal = bundle["features"], bundle["model"], bundle["calibrator"]
    if "channel" in raw:
        for c in ("qr", "link", "collect", "manual"):
            off[f"a_channel_{c}"] = (raw.set_index("txn_id").channel.reindex(off.index) == c).astype(int)
    _, _, test = split_masks(raw.timestamp)
    start = raw.timestamp[test].min()
    is_pay = raw.receiver_vpa.notna()
    if "txn_type" in raw:
        is_pay &= raw.txn_type.isin(["debit", "collect"])

    t0 = time.perf_counter()
    n_hist = features.load_history(until=start, clear=True)
    features.STATUS.update(state="ready")
    load_s = time.perf_counter() - t0

    gnn_ok = graph_service.wait_ready()
    fusion = joblib.load(os.path.join(path("out", "models"), "fusion_precheck.joblib")) if gnn_ok else None
    gnn_off = pd.read_csv(path("data", "gnn_preds")).set_index("txn_id")[f"gnn_prob_s{fusion['gnn_seed']}"] if gnn_ok else None
    client = TestClient(main.app)
    feat_bad, score_diff, lat, bands, n_checks = 0, [], [], [], 0
    gnn_diff, n_fused, xgb_bands = [], 0, []
    bad_examples = []
    for txn, (_, r) in zip(rows(raw[test]), raw[test].iterrows()):
        if not is_pay[r.name]:
            features.update_features(txn)                  # not a payment: keep the store in step with the data
            continue
        body = {"user_id": r.user_id, "payee_vpa": r.receiver_vpa, "amount": float(r.amount), "app": r.app,
                "device_id": r.device_id, "timestamp": r.timestamp.isoformat()}
        if "channel" in raw:
            body.update(channel=r.channel, user_vpa=r.user_vpa)
        if gnn_ok:
            graph_service.prepare(r.timestamp, wait=True)   # this day's embeddings, outside the timed request
        resp = client.post("/api/precheck", json=body)
        resp.raise_for_status()
        out = resp.json()
        n_checks += 1
        lat.append(out["latency_ms"])
        bands.append((out["risk_band"], int(r.is_fraud)))
        snap = storage.DB.predictions.find_one({"pred_id": out["id"]})["features"]
        ref = off.loc[r.txn_id]
        for c in feats:
            if abs(snap[c] - float(ref[c])) > TOL * max(1.0, abs(float(ref[c]))):
                feat_bad += 1
                if len(bad_examples) < 8:
                    bad_examples.append(f"{r.txn_id} {c}: api {snap[c]} vs offline {ref[c]}")
        x = ref[feats].to_numpy(dtype=np.float32).reshape(1, -1)
        x_raw = float(model.predict_proba(x)[0, 1])
        p_xgb = float(cal.predict([x_raw])[0])
        g = out["graph_score"]
        xgb_bands.append(("High" if p_xgb >= bundle["thresholds"]["high"] else
                          "Medium" if p_xgb >= bundle["thresholds"]["medium"] else "Low", int(r.is_fraud)))
        if g["fused"]:
            n_fused += 1
            gnn_diff.append(abs(g["graphsage_prob"] - float(gnn_off[r.txn_id])))
            s = fusion["w"] * x_raw + (1 - fusion["w"]) * g["graphsage_prob"]
            expected = float(fusion["calibrator"].predict(np.array([s], dtype=np.float64))[0])
        else:
            expected = p_xgb
        score_diff.append(abs(out["risk_score"] - round(expected, 3)))

    lat, score_diff = np.array(lat), np.array(score_diff)
    gnn_max = max(gnn_diff) if gnn_diff else float("nan")
    fallbacks = dict(graph_service.GNN["fallbacks"])
    bt = pd.crosstab(pd.Series([b for b, _ in bands], name="band"), pd.Series([y for _, y in bands], name="is_fraud"))
    xt = pd.crosstab(pd.Series([b for b, _ in xgb_bands], name="band"), pd.Series([y for _, y in xgb_bands], name="is_fraud"))
    graph_ok = (not gnn_ok) or (n_fused == n_checks and gnn_max < 1e-6)
    verdict = "PASS" if feat_bad == 0 and score_diff.max() < 1e-9 and graph_ok else "FAIL"
    if gnn_ok:
        graph_rows = (f"| live GraphSAGE probability vs offline gnn_preds.csv (seed {fusion['gnn_seed']}) | max difference "
                      f"{gnn_max:.3g} over {len(gnn_diff):,} checks |\n"
                      f"| checks scored with the fused score ({fusion['version']}, w = {fusion['w']:.1f}) | "
                      f"**{n_fused:,} of {n_checks:,}**; fallbacks to XGBoost alone: {sum(fallbacks.values())} {fallbacks or ''} |")
    else:
        graph_rows = f"| live GraphSAGE score | not available ({graph_service.GNN['error']}): XGBoost-only scores checked |"
    rep = f"""# /api/precheck end-to-end check - {verdict}

Script: `ml/evaluation/precheck_check.py` | data: `{load_config()["data"]["raw"]}` |
{split_label(raw.timestamp)} | model {bundle["version"]} | feature store: {features.BACKEND} | storage: {storage.BACKEND}.

The live feature store was loaded with the {n_hist:,} transactions before the test period ({load_s:.1f} s). Then every
test-period payment ({n_checks:,} checks) was sent through the real `POST /api/precheck` endpoint in time order with its
original details; the other {int(test.sum()) - n_checks:,} test rows (SMS without a payment, incoming credits) were added
to the store directly.

| check | result |
|---|---|
| feature values stored by the API vs offline features ({len(feats)} per check) | **{feat_bad} mismatches** of {n_checks * len(feats):,} |
| API risk score vs trained model + calibrator (+ fusion) on the offline features | max difference {score_diff.max():.3g} (scores are rounded to 3 decimals) |
{graph_rows}

## Risk bands of the checks (rows = band, columns = is_fraud)
API score (fused when the graph score was used):

| band | legit | fraud |
|---|---|---|
""" + "\n".join(f"| {b} | {int(bt.loc[b].get(0, 0))} | {int(bt.loc[b].get(1, 0))} |" for b in bt.index) + """

XGBoost alone on the same checks (its own calibration and thresholds, i.e. without the graph score):

| band | legit | fraud |
|---|---|---|
""" + "\n".join(f"| {b} | {int(xt.loc[b].get(0, 0))} | {int(xt.loc[b].get(1, 0))} |" for b in xt.index) + f"""

## Server-side latency per check (latency_ms: features from Redis, model, graph score, SHAP, fraud type, storage)
| mean | p50 | p95 | p99 | max |
|---|---|---|---|---|
| {lat.mean():.1f} ms | {np.percentile(lat, 50):.1f} ms | {np.percentile(lat, 95):.1f} ms | {np.percentile(lat, 99):.1f} ms | {lat.max():.1f} ms |

Guide target: p95 < 200 ms. In-process test client, in-memory Redis and MongoDB: real servers add one network round trip
each for the feature read, the feature write and the storage write.
"""
    if bad_examples:
        rep += "\n## First mismatches\n" + "\n".join(f"- {e}" for e in bad_examples) + "\n"
    out_path = os.path.join(path("out", "docs"), "results_precheck_check.md")
    open(out_path, "w", encoding="utf-8").write(rep)
    print(rep)
    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main_()
