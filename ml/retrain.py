"""
retrain.py - retraining loop for the pre-payment model (guide Phase 9, Experiment H).

    candidate = XGBoost (config xgb.precheck) trained on a ROLLING window of labelled payments
                [now - val_days - window_days, now - val_days), plus the stored checks that users labelled
    validation = the most recent val_days of labelled payments; the candidate is calibrated (isotonic) and banded
                 (ml/risk.py thresholds) there, exactly like train_precheck_model.py
    shadow     = candidate and live model both score the latest period (the last 7 days); nothing is shown to users
    promote    only if  (a) candidate PR-AUC - live PR-AUC on validation > 1 std of that difference
                            (paired bootstrap over validation payments, 200 resamples), and
                        (b) the candidate's alert rate (share of shadow-period payments >= Medium) <= risk.alert_budget
    on promote the old bundle moves to <models>/archive/ first, so a rollback is one step (--rollback)

Labels from stored checks (backend storage, MongoDB): feedback "fraud" / "not_fraud" (weight 1.0); without
feedback, user_action "reported" -> fraud and "paid_anyway" -> not fraud (weight 0.5); a check on a payee that other
users reported or confirmed as fraud -> fraud (weight 0.5). "cancelled" alone is no label (users also cancel out of
caution). Every stored check carries the feature snapshot from check time, so nothing is recomputed.

Drift (ml/drift.py): PSI per feature and of the live model's calibrated score, between the live model's validation
days (the most recent days it saw) and recent rows / checks. The reference is saved next to the model
(<models>/drift_ref_precheck.joblib); the API serves the same report at GET /api/drift.

Run from the repo root (UPI_CONFIG picks the dataset, as everywhere):
    python ml/retrain.py --reference            drift reference for the deployed precheck model
    python ml/retrain.py --status               drift of the stored checks (needs the API's MongoDB)
    python ml/retrain.py --retrain [--promote]  rolling retrain + shadow comparison (+ promotion if the gate passes)
    python ml/retrain.py --rollback             put the previous model back
    UPI_CONFIG=config_v3_stream.yaml python ml/retrain.py --experiment
                                                Experiment H -> <docs>/results_retrain.md + <images>/retrain_weekly.png
After a promotion, restart the API and re-run ml/fusion_live.py (the old fusion only applies to the old model;
until then the API uses the new model alone).
"""
import argparse
import os
import shutil
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, recall_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import load_config, path, risk_rule, split_masks, xgb_params  # noqa: E402
from risk import thresholds  # noqa: E402
import drift  # noqa: E402
import train_precheck_model as tpm  # noqa: E402

MODELS = path("out", "models")
BUNDLE, ARCHIVE, REF = f"{MODELS}/xgb_precheck.joblib", f"{MODELS}/archive", f"{MODELS}/drift_ref_precheck.joblib"
SHADOW_DAYS = 7


def settings():
    s = {"window_days": 150, "val_days": 30, "first_week_day": None, "weeks": 13, "n_boot": 200}
    s.update(load_config().get("retrain") or {})
    return s


# ---------------- model ----------------
def train(X, y, w, X_val, y_val, seed, version, extra=None):
    """A precheck bundle in the same format as train_precheck_model.py (the API loads it unchanged)."""
    spw = (y == 0).sum() / max((y == 1).sum(), 1)
    m = tpm.make(seed, spw).fit(X, y, sample_weight=w)
    raw_val = m.predict_proba(X_val)[:, 1]
    cal = IsotonicRegression(out_of_bounds="clip").fit(raw_val, y_val)
    t = thresholds(y_val, cal.predict(raw_val))
    return {"model": m, "calibrator": cal, "features": list(X.columns), "version": version,
            "thresholds": {"medium": t["medium"], "high": t["high"]}, "threshold_rule": t,
            "xgb_params": xgb_params("precheck"), **(extra or {})}


def score(b, X):
    """(raw, calibrated) scores of a bundle."""
    raw = b["model"].predict_proba(X[b["features"]].to_numpy(dtype=np.float32))[:, 1]
    return raw, b["calibrator"].predict(raw)


def alert_rate(b, p_cal):
    return float((np.asarray(p_cal) >= b["thresholds"]["medium"]).mean()) if len(p_cal) else 0.0


def gate(y_val, raw_live, raw_cand, cand_alert, n_boot=200, seed=0):
    """Promotion rule: validation PR-AUC gain > 1 std (paired bootstrap) and alert rate within the budget."""
    y_val = np.asarray(y_val)
    diff = average_precision_score(y_val, raw_cand) - average_precision_score(y_val, raw_live)
    rng, boots = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y_val), len(y_val))
        if y_val[i].sum() == 0:
            continue
        boots.append(average_precision_score(y_val[i], raw_cand[i]) - average_precision_score(y_val[i], raw_live[i]))
    sd = float(np.std(boots))
    budget = risk_rule()["alert_budget"]
    better, within = diff > sd, budget is None or cand_alert <= budget
    why = [] if better else [f"PR-AUC gain {diff:+.3f} not above 1 std ({sd:.3f})"]
    why += [] if within else [f"alert rate {cand_alert:.3f} above the budget {budget}"]
    return {"promote": better and within, "pr_auc_gain": round(float(diff), 4), "std": round(sd, 4),
            "alert_rate": round(cand_alert, 4), "why_not": why}


def windows(day, now, s):
    """Masks over rows: rolling training window and validation window, ending at day `now` (exclusive)."""
    va = (day >= now - s["val_days"]) & (day < now)
    tr = (day >= now - s["val_days"] - s["window_days"]) & (day < now - s["val_days"])
    shadow = (day >= now - SHADOW_DAYS) & (day < now)
    return tr, va, shadow


def make_reference(b, X_train, X_val):
    """Drift reference = the validation window (the most recent days the model was calibrated on), for features
    and score. Against all training rows every history-length feature drifts from the first week on (users keep
    building history), which hides real change; X_train is kept for the row count only."""
    return {**drift.reference(X_val[b["features"]], score(b, X_val)[1]), "version": b["version"],
            "train_rows": int(len(X_train))}


# ---------------- stored feedback ----------------
def feedback_rows(feats):
    """Labelled stored checks from the API's storage: (X, y, weight, created_at). Empty without MongoDB data."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend"))
    from services import storage
    db = storage.DB
    bad = {e["entity_id"] for e in db.entities.find({"$or": [{"reports": {"$gt": 0}}, {"confirmed_fraud": {"$gt": 0}}]},
                                                    {"entity_id": 1})}
    rows, ys, ws, ts = [], [], [], []
    for p in db.predictions.find({"mode": "precheck"}, {"features": 1, "feedback_label": 1, "user_action": 1,
                                                        "payee_hash": 1, "created_at": 1}):
        if p.get("feedback_label") in ("fraud", "not_fraud"):
            y, w = int(p["feedback_label"] == "fraud"), 1.0
        elif p.get("user_action") == "reported" or p.get("payee_hash") in bad:
            y, w = 1, 0.5
        elif p.get("user_action") == "paid_anyway":
            y, w = 0, 0.5
        else:
            continue
        f = p.get("features") or {}
        if not all(c in f for c in feats):
            continue
        rows.append([f[c] for c in feats]); ys.append(y); ws.append(w); ts.append(p["created_at"])
    return (pd.DataFrame(rows, columns=feats), np.array(ys, dtype=int), np.array(ws), ts, storage.BACKEND)


# ---------------- production commands ----------------
def data():
    df, pay, feats = tpm.load()
    df = df[pay].reset_index(drop=True)
    df["day"] = (df.timestamp - df.timestamp.min()).dt.days
    return df, feats


def cmd_reference():
    df, feats = data()
    b = joblib.load(BUNDLE)
    tr, va, _ = split_masks(df.timestamp)
    joblib.dump(make_reference(b, df[tr], df[va]), REF)
    print(f"drift reference for {b['version']}: {int(va.sum()):,} validation rows and scores -> {REF}")


def cmd_status(limit=500):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend"))
    from services import storage
    ref = joblib.load(REF)
    docs = storage.recent_checks("precheck", limit)
    if not docs:
        print(f"no stored precheck checks in {storage.BACKEND}")
        return
    X = pd.DataFrame([d["features"] for d in docs])
    s = [d["scores"].get("xgb", d["scores"]["risk"]) for d in docs]
    rep = drift.report(ref, X, s)
    print(f"{len(docs)} recent checks vs reference {ref['version']}: level {rep['level']}, score PSI {rep['score_psi']}, "
          f"retrain {rep['retrain']}")
    for c, v in list(rep["features"].items())[:10]:
        print(f"  {c:32s} PSI {v:.3f} {drift.level(v)}")


def cmd_retrain(promote):
    s = settings()
    df, feats = data()
    live = joblib.load(BUNDLE)
    now = int(df.day.max()) + 1
    tr, va, sh = windows(df.day, now, s)
    Xf, yf, wf, _, backend = feedback_rows(feats)
    X = pd.concat([df.loc[tr, feats], Xf], ignore_index=True)
    y = np.concatenate([df.is_fraud[tr].values, yf])
    w = np.concatenate([np.ones(int(tr.sum())), wf])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
    cand = train(X, y, w, df.loc[va, feats], df.is_fraud[va].values, load_config()["seeds"][0],
                 f"xgb-precheck-v2-r{stamp}", {"trained_on": {"window_days": s["window_days"], "val_days": s["val_days"],
                                                              "dataset_rows": int(tr.sum()), "feedback_rows": len(yf)}})
    g = gate(df.is_fraud[va].values, score(live, df[va])[0], score(cand, df[va])[0],
             alert_rate(cand, score(cand, df[sh])[1]), s["n_boot"])
    print(f"live {live['version']} vs candidate {cand['version']} ({int(tr.sum()):,} dataset rows + {len(yf)} labelled "
          f"stored checks from {backend}): {g}")
    if promote and g["promote"]:
        os.makedirs(ARCHIVE, exist_ok=True)
        old = f"{ARCHIVE}/xgb_precheck_{stamp}_{live['version']}.joblib"
        shutil.copy2(BUNDLE, old)
        joblib.dump(cand, BUNDLE)
        joblib.dump(make_reference(cand, df[tr], df[va]), REF)
        print(f"promoted; old model kept at {old}. Restart the API and re-run ml/fusion_live.py.")
    elif promote:
        print("not promoted:", "; ".join(g["why_not"]))


def cmd_rollback():
    old = sorted(f for f in os.listdir(ARCHIVE) if f.startswith("xgb_precheck_")) if os.path.isdir(ARCHIVE) else []
    if not old:
        sys.exit(f"nothing to roll back to in {ARCHIVE}")
    shutil.copy2(f"{ARCHIVE}/{old[-1]}", BUNDLE)
    os.replace(f"{ARCHIVE}/{old[-1]}", f"{ARCHIVE}/rolled_back_{old[-1]}")
    b = joblib.load(BUNDLE)
    df, _ = data()
    tr, va, _ = split_masks(df.timestamp)
    joblib.dump(make_reference(b, df[tr], df[va]), REF)
    print(f"restored {b['version']} from {old[-1]}; restart the API")


# ---------------- Experiment H ----------------
def week_metrics(b, X, y):
    _, p = score(b, X)
    hi = (p >= b["thresholds"]["high"]).astype(int)
    return {"PR_AUC": average_precision_score(y, p) if y.sum() else np.nan,
            "Recall_High": recall_score(y, hi, zero_division=0), "Alert_rate": alert_rate(b, p)}


def experiment():
    s = settings()
    df, feats = data()
    first, weeks, seeds = s["first_week_day"], s["weeks"], load_config()["seeds"]
    budget = risk_rule()["alert_budget"]
    rows, events = [], []
    t_start = time.time()
    for seed in seeds:
        tr, va, _ = windows(df.day, first, s)
        base = train(df.loc[tr, feats], df.is_fraud[tr].values, None, df.loc[va, feats], df.is_fraud[va].values,
                     seed, "initial")
        state = {k: {"live": base, "ref": make_reference(base, df[tr], df[va]), "retrains": 0, "promotions": 0}
                 for k in ("never", "weekly", "on drift")}
        for k in range(weeks):
            lo, hi = first + 7 * k, first + 7 * (k + 1)
            wk = (df.day >= lo) & (df.day < hi)
            for name, st in state.items():
                m = week_metrics(st["live"], df.loc[wk, feats], df.is_fraud[wk].values)
                rep = drift.report(st["ref"], df.loc[wk, feats], score(st["live"], df[wk])[1])
                rows.append({"seed": seed, "week": k + 1, "strategy": name, **m, "score_psi": rep["score_psi"],
                             "drift_level": rep["level"], "model": st["live"]["version"]})
                due = name == "weekly" or (name == "on drift" and rep["retrain"])
                if not due:
                    continue
                tr, va, sh = windows(df.day, hi, s)              # labels of the week just ended are now known
                cand = train(df.loc[tr, feats], df.is_fraud[tr].values, None, df.loc[va, feats],
                             df.is_fraud[va].values, seed, f"retrained-w{k + 1}")
                g = gate(df.is_fraud[va].values, score(st["live"], df[va])[0], score(cand, df[va])[0],
                         alert_rate(cand, score(cand, df[sh])[1]), s["n_boot"], seed)
                st["retrains"] += 1
                events.append({"seed": seed, "week": k + 1, "strategy": name, **{kk: v for kk, v in g.items() if kk != "why_not"},
                               "why_not": "; ".join(g["why_not"]),
                               "trigger": "schedule" if name == "weekly" else ", ".join(rep["drifted_features"]) or f"score PSI {rep['score_psi']}"})
                if g["promote"]:
                    st["promotions"] += 1
                    st["live"], st["ref"] = cand, make_reference(cand, df[tr], df[va])
        print(f"seed {seed} done ({time.time() - t_start:.0f}s)", flush=True)
    write_experiment(pd.DataFrame(rows), pd.DataFrame(events), s, budget, df)


def write_experiment(r, ev, s, budget, df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    docs, img = path("out", "docs"), path("out", "images")
    os.makedirs(img, exist_ok=True)
    seeds = sorted(int(x) for x in r.seed.unique())
    strategies = ["never", "weekly", "on drift"]
    per_seed = r.groupby(["strategy", "seed"])[["PR_AUC", "Recall_High", "Alert_rate"]].mean()
    late = r[r.week > r.week.max() - 4].groupby(["strategy", "seed"])[["PR_AUC", "Recall_High", "Alert_rate"]].mean()
    n_ev = ev.groupby(["strategy", "seed"]).size() if len(ev) else pd.Series(dtype=int)
    n_pro = ev[ev.promote].groupby(["strategy", "seed"]).size() if len(ev) else pd.Series(dtype=int)

    def ms(frame, st, col):
        v = frame.loc[st][col].values
        return f"{v.mean():.3f} ± {v.std():.3f}"

    def cnt(series, st):
        v = np.array([series.get((st, sd), 0) for sd in seeds], dtype=float)
        return f"{v.mean():.1f} ± {v.std():.1f}"

    summary = "\n".join(
        f"| {st} | {ms(per_seed, st, 'PR_AUC')} | {ms(per_seed, st, 'Recall_High')} | {ms(per_seed, st, 'Alert_rate')} | "
        f"{ms(late, st, 'PR_AUC')} | {ms(late, st, 'Recall_High')} | {cnt(n_ev, st)} | {cnt(n_pro, st)} |"
        for st in strategies)
    wk = r.groupby(["strategy", "week"])[["PR_AUC", "Recall_High", "Alert_rate", "score_psi"]].mean().round(3)
    weekly = "\n".join(
        f"| {w} | " + " | ".join(f"{wk.loc[(st, w), 'PR_AUC']:.3f}" for st in strategies) + " | "
        + " | ".join(f"{wk.loc[(st, w), 'Alert_rate']:.3f}" for st in strategies)
        + f" | {wk.loc[('never', w), 'score_psi']:.3f} |" for w in sorted(r.week.unique()))
    if len(ev):
        why = ev[~ev.promote].why_not.str.split("; ").explode()
        blocked = why.str.extract(r"^(PR-AUC gain|alert rate)")[0].value_counts().to_dict()
        trig = ev[ev.strategy == "on drift"]
        first_trig = trig.trigger.str.split(", ").explode().value_counts().head(6).to_dict() if len(trig) else {}
    else:
        blocked, first_trig = {}, {}
    lv = r[r.strategy == "never"].drift_level.value_counts().to_dict()
    new = df[(df.day >= s['first_week_day']) & (df.day < s['first_week_day'] + 7 * s['weeks'])]
    wk_no = (new.day - s['first_week_day']) // 7
    per_week, fraud_week = new.groupby(wk_no).size(), new.groupby(wk_no).is_fraud.sum()
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for st in strategies:
        g = r[r.strategy == st].groupby("week")
        for a, col in zip(ax, ["PR_AUC", "Recall_High", "Alert_rate"]):
            m, sd = g[col].mean(), g[col].std(ddof=0)
            a.plot(m.index, m.values, marker="o", ms=3, label=st)
            a.fill_between(m.index, m - sd, m + sd, alpha=0.15)
    for a, t in zip(ax, ["PR-AUC (calibrated score)", "Recall at High", "Share of payments >= Medium"]):
        a.set_title(t); a.set_xlabel("week of new data"); a.grid(alpha=0.3)
    if budget is not None:
        ax[2].axhline(budget, color="grey", ls="--", lw=1, label="alert budget")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(f"{img}/retrain_weekly.png", dpi=130)
    first_day = df.timestamp.min().normalize()
    rep = f"""# Experiment H - retraining loop: never vs weekly vs on drift

Script: `ml/retrain.py --experiment` with `config_v3_stream.yaml`. Data: one longer run of the v3 generator
(`python ml/generate_v3.py -n 45200 --users 1000 --days 271 --seed 7 -o data/raw/upi_v3_stream.csv`, then the usual
graph and feature scripts), {len(df):,} payments. The first model is trained on days 0-{s['first_week_day'] - s['val_days'] - 1}
and calibrated / banded on days {s['first_week_day'] - s['val_days']}-{s['first_week_day'] - 1}; then {s['weeks']} weeks of new
payments arrive in time order (days {s['first_week_day']}-{s['first_week_day'] + 7 * s['weeks'] - 1}, from
{(first_day + pd.Timedelta(days=s['first_week_day'])):%d %b %Y}). Each week is scored by whatever model is live that week;
its labels (the stored, noisy labels) are known at the end of the week. Mean ± std over seeds {seeds} (the XGBoost seed;
the data stream is the same for every seed).

The loop retrains the XGBoost pre-payment model (`xgb_precheck` format, scored without the GraphSAGE fusion, so
the weeks are compared on the XGBoost score alone). In the API a promoted model no longer matches
`fusion_precheck.joblib` (fitted for a fixed XGBoost version), so `/api/precheck` uses that model alone until
`ml/fusion_live.py` is re-run; the deployed fusion files are not touched by this experiment.

Strategies:
- **never**: the first model stays live.
- **weekly**: after every week, a candidate is trained on the last {s['window_days']} labelled days before a
  {s['val_days']}-day validation window ending now, shadow-scored next to the live model, and promoted only if
  validation PR-AUC gain > 1 std (paired bootstrap, {s['n_boot']} resamples) and its share of last-week payments >= Medium
  is within the alert budget ({budget}).
- **on drift**: the same candidate and gate, but only in weeks where `ml/drift.py` flags drift against the live model's
  reference (its {s['val_days']} validation days): a feature with PSI >= {drift.DRIFT} (features that grow with time by design are excluded:
  {", ".join(sorted(drift.GROWS_WITH_TIME))}) or score PSI >= {drift.WARN}.

## Summary (per seed: mean over weeks, then mean ± std over seeds)
| strategy | PR-AUC, all weeks | recall at High, all weeks | share >= Medium, all weeks | PR-AUC, last 4 weeks | recall at High, last 4 weeks | retrains | promotions |
|---|---|---|---|---|---|---|---|
{summary}

Drift level of the first model's weeks (all seeds): {lv}. Largest score PSI: {r[r.strategy == 'never'].score_psi.max():.3f}.
Candidates not promoted, by reason (all seeds; one candidate can fail both): {blocked or "none"}.
Most frequent drift triggers ("on drift" retrains): {first_trig or "none"}.

## Week by week (mean over seeds)
| week | PR-AUC never | PR-AUC weekly | PR-AUC on drift | >= Medium never | >= Medium weekly | >= Medium on drift | score PSI of the first model |
|---|---|---|---|---|---|---|---|
{weekly}

![weekly PR-AUC, recall at High and alert rate](images/retrain_weekly.png)

Weekly numbers are noisy: one week has {per_week.min():,}-{per_week.max():,} payments ({fraud_week.min()}-{fraud_week.max()} labelled fraud).
The PR-AUC here is on the calibrated score (isotonic steps create ties), as in `results_precheck.md`.
"""
    open(f"{docs}/results_retrain.md", "w", encoding="utf-8").write(rep)
    r.to_csv(f"{docs}/results_retrain_weekly.csv", index=False)
    ev.to_csv(f"{docs}/results_retrain_events.csv", index=False)
    print(rep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--reference", action="store_true")
    g.add_argument("--status", action="store_true")
    g.add_argument("--retrain", action="store_true")
    g.add_argument("--rollback", action="store_true")
    g.add_argument("--experiment", action="store_true")
    ap.add_argument("--promote", action="store_true", help="with --retrain: promote if the gate passes")
    a = ap.parse_args()
    if a.reference:
        cmd_reference()
    elif a.status:
        cmd_status()
    elif a.retrain:
        cmd_retrain(a.promote)
    elif a.rollback:
        cmd_rollback()
    else:
        experiment()
