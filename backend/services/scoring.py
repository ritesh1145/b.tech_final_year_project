"""
PLACEHOLDER scorer (rule based). It returns the SAME shape the real model will,
so frontend and API work today. Replace score_sms() with:
    XGBoost probability (Ritesh)  +  SHAP top factors (Aditi)  +  graph evidence (Pareekshit)
"""
from typing import List, Tuple
from schemas import ParsedSMS, Factor

MODEL_VERSION = "placeholder-rules-v0"
SCAM_WORDS = ["refund", "winprize", "secure", "kyc", "cashback", "lottery",
              "verify", "support", "helpdesk", "reward"]


def band(score: float) -> str:
    return "High" if score >= 0.7 else "Medium" if score >= 0.3 else "Low"


def score_sms(p: ParsedSMS, text: str) -> Tuple[float, List[Factor]]:
    f: List[Factor] = []
    if p.contains_url_or_phone:
        f.append(Factor(feature="contains_url_or_phone", impact=0.35,
                        description="SMS contains a link or phone number"))
    if p.urgency_score >= 4:
        f.append(Factor(feature="urgency_score", impact=0.30,
                        description="Strong urgency language (blocked / expired / suspended)"))
    elif p.urgency_score == 3:
        f.append(Factor(feature="urgency_score", impact=0.15,
                        description="Time-pressure language"))
    if p.vpa and any(w in p.vpa for w in SCAM_WORDS):
        f.append(Factor(feature="suspicious_vpa_name", impact=0.25,
                        description=f"Payee {p.vpa} looks like a scam handle"))
    if p.txn_type == "request":
        f.append(Factor(feature="collect_request", impact=0.20,
                        description="Asks you to approve a payment request / enter PIN"))
    if p.amount is not None and p.amount >= 20000:
        f.append(Factor(feature="amount", impact=0.10,
                        description=f"High amount (Rs {p.amount:,.0f})"))
    if not f:
        f.append(Factor(feature="no_risk_signals", impact=-0.10,
                        description="No risky text patterns found"))
    score = min(max(0.05 + sum(x.impact for x in f), 0.01), 0.99)
    f.sort(key=lambda x: abs(x.impact), reverse=True)
    return round(score, 3), f[:5]
