"""
precheck_service.py - scores a payment BEFORE the user enters the PIN (guide, Phase 4.3).

Input: who pays, to whom, how much, through which channel (QR / link / collect / typed), optionally the
text the user saw (collect-request note, payment-link message). There is no transaction SMS yet, so the
model is xgb_precheck (ml/train_precheck_model.py): payment features + the live history and graph features
from the Redis feature store (services/features.py, parity-checked against the training data).

Flow:  build features -> XGBoost -> isotonic calibration -> Low / Medium / High (validation thresholds)
       -> SHAP top reasons in plain words -> fraud type + advice (Medium or higher) -> record the attempt
"""
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd

from schemas import Factor
from services import features

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
from config import path  # noqa: E402

SCAM_WORDS = ["refund", "winprize", "secure", "kyc", "cashback", "lottery", "verify", "support", "helpdesk", "reward"]
READY, ERROR = False, ""
try:
    BUNDLE = joblib.load(Path(path("out", "models")) / "xgb_precheck.joblib")
    MODEL, CAL, FEATURES = BUNDLE["model"], BUNDLE["calibrator"], BUNDLE["features"]
    THRESHOLDS, VERSION = BUNDLE["thresholds"], BUNDLE["version"]
    MODEL.set_params(n_jobs=1)
    import shap
    EXPLAINER = shap.TreeExplainer(MODEL)
    READY = True
except Exception as e:                                   # noqa: BLE001 - /api/precheck answers 503 with the reason
    ERROR = f"{type(e).__name__}: {e} (run: python ml/train_precheck_model.py)"


def band(p: float) -> str:
    return "High" if p >= THRESHOLDS["high"] else "Medium" if p >= THRESHOLDS["medium"] else "Low"


def payment_features(amount: float, ts: datetime, payee: str, app: Optional[str], channel: str) -> dict:
    """The non-history features, computed exactly like build_features.group_a / train_precheck_model."""
    f = {"a_amount": amount, "a_log_amount": math.log1p(amount), "a_hour": ts.hour, "a_dow": ts.weekday(),
         "a_is_night": int(ts.hour < 6), "a_vpa_scam_word": int(any(w in payee.lower() for w in SCAM_WORDS))}
    for name in FEATURES:
        if name.startswith("a_app_"):
            f[name] = int(app == name[len("a_app_"):])
        elif name.startswith("a_channel_"):
            f[name] = int(channel == name[len("a_channel_"):])
    return f


def _num(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.1f}".rstrip("0").rstrip(".")


def describe(name: str, f: dict) -> str:
    """Plain-language reason, worded for the actual value (guide 4.2)."""
    v = f.get(name, 0)
    n = int(round(v)) if isinstance(v, (int, float)) else v
    if name in ("a_amount", "a_log_amount"):
        return f"Amount Rs {f['a_amount']:,.0f}"
    if name in ("a_hour", "a_is_night"):
        return "Late-night payment (before 6 am)" if f["a_is_night"] else f"Payment at {f['a_hour']}:00"
    if name in ("b_amount_vs_user_mean", "b_amount_vs_user_max"):
        if not f["g_user_history_len"]:
            return "First payment from this account"
        what = "your usual amount" if name.endswith("mean") else "your largest earlier payment"
        return f"{v:.1f}x {what}" if v >= 1 else f"{v:.0%} of {what}"
    if name == "b_hours_since_last":
        if v >= 9999:
            return "First payment from this account"
        return f"{_num(v)} hours since your last payment" if v >= 1 else f"{v * 60:.0f} minutes since your last payment"
    if name == "b_hour_deviation":
        return f"Unusual time for you ({_num(v)} h from your usual hour)" if v >= 3 else "Your usual time of day"
    pl = lambda one, many: one if n == 1 else many  # noqa: E731  (1 payment / 2 payments)
    text = {
        "a_dow": "Day of the week",
        "a_vpa_scam_word": "Payee name looks like a scam handle (refund / kyc / helpdesk...)" if v else "Payee name looks ordinary",
        "b_txn_count_24h": f"{n} {pl('payment', 'payments')} from you in the last 24 hours",
        "b_user_unique_vpas": f"You have paid {n} different {pl('person', 'people')} before",
        "g_vpa_distinct_payers_total": f"{n} different {pl('person has', 'people have')} paid this payee" if n else "Nobody has paid this payee before",
        "g_vpa_distinct_payers_24h": f"Payee received money from {n} {pl('person', 'people')} in the last 24 hours",
        "g_vpa_txn_count_1h": f"{n} {pl('payment', 'payments')} to this payee in the last hour",
        "g_vpa_never_seen_before": "Brand-new payee: nobody has paid it before" if v else "Payee is known in the network",
        "g_device_distinct_users": f"{n} {pl('account has', 'accounts have')} used this device",
        "g_user_is_new_vpa": "First payment to this person" if v else "You have paid this person before",
        "g_user_txn_count_10min": f"{n} other {pl('payment', 'payments')} from you in the last 10 minutes",
        "g_user_history_len": f"{n} earlier {pl('payment', 'payments')} from this account",
        "g_vpa_out_txn_24h": f"Payee's account sent money on {n} {pl('time', 'times')} in the last 24 hours",
    }
    if name in text:
        return text[name]
    if name.startswith("a_app_"):
        return f"Paying with {name[6:]}" if v else f"Not paying with {name[6:]}"
    if name.startswith("a_channel_"):
        return f"Payment by {name[10:]}" if v else f"Not a {name[10:]} payment"
    return name


def score(*, user_id: str, payee: str, amount: float, channel: str, app: Optional[str], device_id: Optional[str],
          user_vpa: Optional[str], ts: datetime, record: bool, txn_id: str, k: int = 5):
    """Returns (risk score, band, factors, base value, feature dict)."""
    txn = {"txn_id": txn_id, "timestamp": pd.Timestamp(ts), "user_id": user_id, "receiver_vpa": payee,
           "device_id": device_id or f"unknown-device:{user_id}", "amount": amount,
           "txn_type": "collect" if channel == "collect" else "debit",          # as in the training data
           "user_vpa": user_vpa}
    live = features.check_and_record(txn) if record else features.get_features(txn)
    f = {**payment_features(amount, ts, payee, app, channel), **live}
    x = np.array([[f.get(c, 0.0) for c in FEATURES]], dtype=np.float32)
    raw = float(MODEL.predict_proba(x)[0, 1])
    p = float(CAL.predict([raw])[0])
    sv = EXPLAINER.shap_values(x)
    sv = np.asarray(sv[1] if isinstance(sv, list) else sv)[0]
    base = float(np.ravel(EXPLAINER.expected_value)[-1])
    merged = {}                                          # amount + log amount, hour + night: one reason each
    for name, val in zip(FEATURES, sv):
        key = {"a_log_amount": "a_amount", "a_is_night": "a_hour"}.get(name, name)
        merged[key] = merged.get(key, 0.0) + float(val)
    top = sorted(merged.items(), key=lambda kv: -abs(kv[1]))[:k]
    factors: List[Factor] = [Factor(feature=n, impact=round(v, 3), description=describe(n, f)) for n, v in top]
    return round(p, 3), band(p), factors, round(base, 3), {c: f.get(c, 0.0) for c in FEATURES}


def info() -> dict:
    return {"ready": READY, "error": ERROR or None, "version": VERSION if READY else None,
            "thresholds": THRESHOLDS if READY else None, "feature_store": features.info()}
