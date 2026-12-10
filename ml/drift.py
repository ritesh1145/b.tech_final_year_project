"""
drift.py - is recent data still like the data the live model was trained on? (guide, Phase 9)

Population Stability Index per feature and for the model score:
    PSI = sum over bins of (cur% - ref%) * ln(cur% / ref%)
Bins are deciles of the REFERENCE values (the live model's validation days, ml/retrain.py), so the
reference has ~10% in every bin; a feature with few distinct values gets one bin per value.
Levels (the usual rule of thumb): PSI < 0.10 stable, 0.10-0.25 warning, >= 0.25 drift.

Some features grow with time by design (how long a user's history is, how many people ever paid a payee); they
drift on every live system and say nothing about fraud changing. They are reported but do not trigger retraining.

    ref = reference(train_df[feats], val_scores)          # saved next to the model (ml/retrain.py)
    rep = report(ref, recent_df[feats], recent_scores)    # {"level", "score_psi", "features": {...}, "retrain": bool}
"""
import numpy as np
import pandas as pd

WARN, DRIFT = 0.10, 0.25
EPS = 1e-4
GROWS_WITH_TIME = {"g_user_history_len", "b_user_unique_vpas", "g_vpa_distinct_payers_total"}


def _edges(x):
    x = np.asarray(x, dtype=float)
    u = np.unique(x)
    if len(u) <= 10:                                     # categorical / small integer feature: one bin per value
        return np.concatenate([[-np.inf], (u[:-1] + u[1:]) / 2, [np.inf]])
    q = np.unique(np.quantile(x, np.linspace(0, 1, 11)[1:-1]))
    return np.concatenate([[-np.inf], q, [np.inf]])


def _shares(x, edges):
    c, _ = np.histogram(np.asarray(x, dtype=float), bins=edges)
    return np.maximum(c / max(c.sum(), 1), EPS)


def psi_from(ref_shares, edges, cur):
    cur_shares = _shares(cur, edges)
    return float(np.sum((cur_shares - ref_shares) * np.log(cur_shares / ref_shares)))


def level(v):
    return "drift" if v >= DRIFT else "warning" if v >= WARN else "stable"


def reference(X: pd.DataFrame, scores) -> dict:
    """Bin edges and shares of every feature (training rows) and of the score (validation scores)."""
    out = {"features": {}, "n_rows": int(len(X))}
    for c in X.columns:
        e = _edges(X[c].values)
        out["features"][c] = {"edges": e, "shares": _shares(X[c].values, e)}
    e = _edges(scores)
    out["score"] = {"edges": e, "shares": _shares(scores, e), "n": int(len(scores))}
    return out


def report(ref: dict, X: pd.DataFrame, scores=None) -> dict:
    feats = {c: round(psi_from(r["shares"], r["edges"], X[c].values), 4)
             for c, r in ref["features"].items() if c in X.columns}
    score_psi = (round(psi_from(ref["score"]["shares"], ref["score"]["edges"], scores), 4)
                 if scores is not None and len(scores) else None)
    trigger = [c for c, v in feats.items() if v >= DRIFT and c not in GROWS_WITH_TIME]
    worst = max([v for c, v in feats.items() if c not in GROWS_WITH_TIME] + [score_psi or 0.0])
    return {"level": level(worst), "score_psi": score_psi,
            "score_level": level(score_psi) if score_psi is not None else None,
            "features": dict(sorted(feats.items(), key=lambda kv: -kv[1])),
            "drifted_features": trigger, "grows_with_time": sorted(GROWS_WITH_TIME & set(feats)),
            "retrain": bool(trigger) or (score_psi is not None and score_psi >= WARN), "n_rows": int(len(X))}
