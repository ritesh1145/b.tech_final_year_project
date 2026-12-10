"""
risk.py - turns calibrated scores into Low / Medium / High. One rule for every script that sets thresholds
(train_precheck_model.py now, the retraining pipeline later), read from the risk: section of the config.

  High   = lowest score where validation precision reaches risk.high_precision (0.8)
  Medium = highest score where validation recall is still >= risk.medium_recall (0.9, the guide's rule),
           raised if needed so that at most risk.alert_budget (10%) of validation payments are Medium or higher.

Why the cap: on v3 the payee-only precheck cannot separate fraud well enough at recall 0.9, and the plain
rule flags about 70% of all payments, which users would learn to ignore. With the cap the band stays useful;
the report shows both rules so the trade-off is visible. On v2 the cap does not bind.

    from risk import thresholds, band
    t = thresholds(y_val, p_val)      # {"medium": .., "high": .., "medium_by_recall": .., "medium_by_budget": ..}
    band(0.42, t)                     # 'Medium'
"""
import numpy as np
from sklearn.metrics import precision_recall_curve

from config import risk_rule


def thresholds(y_val, p_val, rule=None):
    rule = rule or risk_rule()
    y_val, p_val = np.asarray(y_val), np.asarray(p_val, dtype=float)
    pr, rc, th = precision_recall_curve(y_val, p_val)
    ok_p = np.where(pr[:-1] >= rule["high_precision"])[0]
    high = float(th[ok_p[0]]) if len(ok_p) else float(th[-1])
    ok_r = np.where(rc[:-1] >= rule["medium_recall"])[0]
    by_recall = float(th[ok_r[-1]]) if len(ok_r) else float(th[0])
    by_budget = None
    if rule.get("alert_budget") is not None:
        # lowest score whose share of validation rows at or above it is within the budget
        cands = np.unique(p_val)
        share = np.array([(p_val >= c).mean() for c in cands])
        ok = cands[share <= rule["alert_budget"]]
        by_budget = float(ok[0]) if len(ok) else float(cands[-1])
    medium = by_recall if by_budget is None else max(by_recall, by_budget)
    return {"medium": min(medium, high), "high": high,
            "medium_by_recall": min(by_recall, high), "medium_by_budget": by_budget, "rule": dict(rule)}


def band(p, t):
    return "High" if p >= t["high"] else "Medium" if p >= t["medium"] else "Low"
