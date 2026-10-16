"""
categorizer.py - the three-layer fraud-type categoriser (guide, Phase 5.1).

  1. rules      (rules.py)          - precise, win when they match
  2. classifier (multi-class XGBoost trained on fraud rows only, train_categorizer.py)
  3. SHAP fallback when the classifier's top probability is below 0.5:
       graph features dominate the risk explanation -> C8, amount dominates -> C9

Shared by the evaluation (train_categorizer.py) and the API (backend/services/category_service.py).
"""
from typing import Dict, List, Optional, Tuple

from rules import apply_rules
from taxonomy import NAMES

AMOUNT_FEATURES = {"a_amount", "a_log_amount", "b_amount_vs_user_mean", "b_amount_vs_user_max"}
BURST_FEATURES = {"g_user_txn_count_10min", "b_txn_count_24h"}


def shap_fallback(shap_factors: List[Tuple[str, float]]) -> Optional[str]:
    """shap_factors: (feature, impact) of the RISK model. Looks at the strongest push towards fraud."""
    pos = sorted((f for f in shap_factors if f[1] > 0), key=lambda f: -f[1])
    if not pos:
        return None
    top = pos[0][0]
    if top in AMOUNT_FEATURES:
        return "C9"
    if top.startswith("g_") and top not in BURST_FEATURES:
        return "C8"
    return None


def categorize(text: str, contains_url_or_phone: int, sender_header: Optional[str],
               recent_txn_10min: Optional[float], proba: Optional[Dict[str, float]],
               shap_factors: List[Tuple[str, float]]) -> dict:
    """Returns primary / secondary category, confidence and the layer that decided (rule, model, shap)."""
    ranked = sorted(proba.items(), key=lambda kv: -kv[1]) if proba else []
    rule, why = apply_rules(text, contains_url_or_phone, sender_header, recent_txn_10min)
    if rule:
        second = next((c for c, _ in ranked if c != rule), None)
        out = dict(primary=rule, secondary=second, confidence=0.95, source="rule", reason=why)
    elif ranked and ranked[0][1] >= 0.5:
        out = dict(primary=ranked[0][0], secondary=ranked[1][0] if len(ranked) > 1 else None,
                   confidence=round(ranked[0][1], 3), source="model",
                   reason="Category classifier trained on past fraud cases")
    else:
        fb = shap_fallback(shap_factors)
        if fb:
            second = next((c for c, _ in ranked if c != fb), None)
            why = ("Network evidence around the payee drives the risk" if fb == "C8"
                   else "The amount is the main reason for the risk")
            out = dict(primary=fb, secondary=second, confidence=round(ranked[0][1], 3) if ranked else 0.0,
                       source="shap", reason=why)
        elif ranked:
            out = dict(primary=ranked[0][0], secondary=ranked[1][0] if len(ranked) > 1 else None,
                       confidence=round(ranked[0][1], 3), source="model",
                       reason="Best guess of the category classifier (low confidence)")
        else:
            return dict(primary=None, secondary=None, confidence=0.0, source="none", reason="")
    out["primary_name"] = NAMES.get(out["primary"])
    out["secondary_name"] = NAMES.get(out["secondary"]) if out["secondary"] else None
    return out
