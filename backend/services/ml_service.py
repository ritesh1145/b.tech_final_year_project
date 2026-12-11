"""
ml_service.py - loads the trained models and explains every prediction with SHAP.

Two modes:
  text_only    : any pasted SMS -> xgb_sms_v2.joblib (SMS checker v2: is the message itself a scam?, ml/sms/,
                 docs/results_sms_v2.md); falls back to the old xgb_text.joblib (10 features) if v2 is missing
  full_context : a known transaction -> xgb_abc.joblib (36 features: SMS + user history + graph)
"""
import math
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from schemas import Factor, ParsedSMS

ROOT = Path(__file__).resolve().parents[2]            # project root
sys.path.insert(0, str(ROOT / "ml"))
from config import path, split_masks  # noqa: E402  (data paths + time split from config.yaml)
sys.path.insert(0, str(ROOT / "ml" / "sms"))
import sms_features  # noqa: E402  (SMS checker v2 features, shared with ml/sms/train_sms_model.py)

MODELS = Path(path("out", "models"))
FEATURES_CSV = Path(path("data", "features"))
RAW_CSV = Path(path("data", "raw"))

SCAM_WORDS = ["refund", "winprize", "secure", "kyc", "cashback", "lottery", "verify", "support", "helpdesk", "reward"]

# Human-readable names for the explanation bars
LABELS = {
    "a_amount": "Amount (Rs)", "a_log_amount": "Amount (log scale)", "a_sms_len": "SMS length",
    "a_contains_url_or_phone": "Contains link or phone number", "a_urgency": "Urgency level (1-5)",
    "a_has_pin_word": "Mentions UPI PIN", "a_has_request_word": "Payment-request wording",
    "a_has_refund_word": "Refund / cashback / reward wording", "a_vpa_missing": "No payee in SMS",
    "a_vpa_scam_word": "Payee name looks like a scam handle", "a_hour": "Hour of day",
    "a_dow": "Day of week", "a_is_night": "Night-time transaction",
    "a_sender_registered": "SMS from a registered bank header", "a_sender_numeric": "SMS from a plain phone number",
    "a_sender_other": "SMS from an unusual sender id",
    "b_amount_vs_user_mean": "Amount vs this user's average", "b_amount_vs_user_max": "Amount vs this user's largest payment",
    "b_hours_since_last": "Hours since user's previous transaction", "b_txn_count_24h": "User's transactions in last 24h",
    "b_user_unique_vpas": "Different payees this user has paid", "b_hour_deviation": "Unusual hour for this user",
    "g_vpa_distinct_payers_total": "Different people who paid this payee (ever)",
    "g_vpa_distinct_payers_24h": "Different people who paid this payee (24h)",
    "g_vpa_txn_count_1h": "Payments to this payee in last hour",
    "g_vpa_never_seen_before": "Payee never seen in the system",
    "g_device_distinct_users": "Accounts seen on this device",
    "g_user_is_new_vpa": "User never paid this payee before",
    "g_user_txn_count_10min": "User's transactions in last 10 minutes",
    "g_user_history_len": "Number of earlier transactions by user",
}

# Yes / no features read better as a sentence than as "...: 1"
FLAGS = {
    "a_contains_url_or_phone": ("Contains a link or phone number", "No link or phone number"),
    "a_has_pin_word": ("Mentions the UPI PIN", "Does not mention the UPI PIN"),
    "a_has_request_word": ("Uses payment-request wording", "No payment-request wording"),
    "a_has_refund_word": ("Mentions a refund, cashback or reward", "No refund or reward wording"),
    "a_vpa_missing": ("No payee named in the SMS", "Payee named in the SMS"),
    "a_vpa_scam_word": ("Payee name looks like a scam handle", "Payee name looks ordinary"),
    "a_is_night": ("Night-time transaction", "Daytime transaction"),
    "a_sender_registered": ("Sent from a registered bank sender", "Not from a registered bank sender"),
    "a_sender_numeric": ("Sent from a plain phone number", "Not from a plain phone number"),
    "a_sender_other": ("Unusual sender id", "Usual sender id"),
    "g_vpa_never_seen_before": ("Payee never seen in the system", "Payee is known in the system"),
    "g_user_is_new_vpa": ("First payment to this payee", "Has paid this payee before"),
}


def describe(f: str, val: float) -> str:
    if f in FLAGS:
        return FLAGS[f][0] if val >= 0.5 else FLAGS[f][1]
    if f in ("a_amount", "a_log_amount") and val == 0:
        return "No payment amount in the SMS (it asks you to act instead)"
    if f == "a_sms_len":
        return f"Message length: {val:,.0f} characters"
    if f == "a_urgency":
        return f"Urgency level {val:.0f} of 5"
    shown = f"{val:,.0f}" if abs(val) >= 100 else f"{val:.2f}".rstrip("0").rstrip(".")
    return f"{LABELS.get(f, f)}: {shown}"


def as_array(X: pd.DataFrame) -> np.ndarray:
    """Model input as float32 (XGBoost uses float32 inside, so scores are unchanged). A 1-row DataFrame
    costs ~10 ms of pandas overhead per call in predict_proba / TreeExplainer; the array costs ~1 ms."""
    return X.to_numpy(dtype=np.float32)


def band(p: float, thr: float) -> str:
    low = min(0.2, thr / 2)
    return "High" if p >= thr else "Medium" if p >= low else "Low"


class MLService:
    def __init__(self):
        self.ready = False
        self.error = ""
        self.sms = None
        try:
            self.text = joblib.load(MODELS / "xgb_text.joblib")
            self.full = joblib.load(MODELS / "xgb_abc.joblib")
            for b in (self.text, self.full):         # one row per request: threads only add overhead (results_latency.md)
                b["model"].set_params(n_jobs=1)
            self.explainers = {k: self._explainer(b["model"]) for k, b in (("text", self.text), ("full", self.full))}
            self.sms = None
            if (MODELS / "xgb_sms_v2.joblib").exists():
                self.sms = joblib.load(MODELS / "xgb_sms_v2.joblib")
                self.sms["model"].set_params(n_jobs=1)
                self.explainers["sms"] = self._explainer(self.sms["model"])
            self.feat = pd.read_csv(FEATURES_CSV, parse_dates=["timestamp"]).set_index("txn_id")
            self.raw = pd.read_csv(RAW_CSV, parse_dates=["timestamp"]).set_index("txn_id")
            self.ready = True
        except Exception as e:                       # backend still starts, health shows the reason
            self.error = f"{type(e).__name__}: {e}"

    # ---------- SHAP ----------
    @staticmethod
    def _explainer(model):
        try:
            import shap
            return shap.TreeExplainer(model)
        except Exception:
            return None                              # falls back to XGBoost's built-in TreeSHAP

    def _shap(self, key: str, X: pd.DataFrame) -> Tuple[np.ndarray, float]:
        ex, model = self.explainers[key], self._bundle(key)["model"]
        if ex is not None:
            try:
                v = ex.shap_values(as_array(X))
                v = v[1] if isinstance(v, list) else v
                base = ex.expected_value
                base = float(np.ravel(base)[-1])
                return np.asarray(v)[0], base
            except Exception:
                pass
        contrib = model.get_booster().predict(__import__("xgboost").DMatrix(X), pred_contribs=True)
        return contrib[0, :-1], float(contrib[0, -1])

    def _bundle(self, key: str) -> dict:
        return {"text": self.text, "full": self.full, "sms": self.sms}[key]

    def _explain(self, key: str, X: pd.DataFrame, top: int = 6):
        bundle = self._bundle(key)
        p = float(bundle["model"].predict_proba(as_array(X))[0, 1])
        sv, base = self._shap(key, X)
        idx = np.argsort(-np.abs(sv))[:top]
        factors: List[Factor] = []
        for i in idx:
            f = X.columns[i]
            val = X.iloc[0, i]
            text = sms_features.describe(f, float(val)) if key == "sms" else describe(f, float(val))
            factors.append(Factor(feature=f, impact=round(float(sv[i]), 3), description=text))
        return p, factors, round(base, 3), band(p, bundle["threshold"]), bundle["threshold"]

    # ---------- text-only ----------
    def text_features(self, text: str, parsed: ParsedSMS) -> pd.DataFrame:
        t = text.lower()
        amt = parsed.amount or 0.0
        vpa = (parsed.vpa or "").lower()
        row = {
            "a_amount": amt, "a_log_amount": math.log1p(amt), "a_sms_len": len(text),
            "a_contains_url_or_phone": parsed.contains_url_or_phone, "a_urgency": parsed.urgency_score,
            "a_has_pin_word": int("pin" in t),
            "a_has_request_word": int(bool(re.search("request|approve|collect", t))),
            "a_has_refund_word": int(bool(re.search("refund|cashback|reward|prize", t))),
            "a_vpa_missing": int(parsed.vpa is None),
            "a_vpa_scam_word": int(any(w in vpa for w in SCAM_WORDS)),
        }
        return pd.DataFrame([row])[self.text["features"]]

    def analyze_text(self, text: str, parsed: ParsedSMS):
        return self._explain("text", self.text_features(text, parsed))

    def analyze_sms_v2(self, text: str, parsed: ParsedSMS, sender: Optional[str] = None):
        """SMS checker v2. Returns (p, factors, base, band, threshold, safe_reason). A standard bank alert or OTP
        message with no scam signal is capped at Low by sms_features.safe_reason (the reason is shown first)."""
        f = sms_features.features(text, sender, parsed)
        X = pd.DataFrame([f])[self.sms["features"]]
        p, factors, base, b, thr = self._explain("sms", X)
        reason = sms_features.safe_reason(f)
        if reason and b != "Low":
            b = "Low"
            p = min(p, round(min(0.2, thr / 2) - 0.001, 3))
        if reason:
            factors.insert(0, Factor(feature="safe_pattern", impact=0.0, description=reason))
        return p, factors, base, b, thr, reason

    # ---------- full context ----------
    def samples(self, n: int = 24) -> list:
        test_ids = self.feat[split_masks(self.feat.timestamp)[2]]
        fr = test_ids[test_ids.is_fraud == 1]
        lg = test_ids[test_ids.is_fraud == 0]
        pick = pd.concat([fr.groupby("fraud_scenario").head(2), lg.sample(n=min(len(lg), 12), random_state=7)])
        out = []
        for tid, r in pick.sample(frac=1, random_state=1).iterrows():
            out.append({"txn_id": tid, "when": str(r.timestamp), "scenario": r.fraud_scenario,
                        "is_fraud": int(r.is_fraud), "preview": self.raw.loc[tid, "sms_text"][:70]})
        return out

    def analyze_txn(self, txn_id: str):
        if txn_id not in self.feat.index:
            return None
        X = self.feat.loc[[txn_id], self.full["features"]]
        r = self.raw.loc[txn_id]
        return self._explain("full", X), r


SERVICE = MLService()
