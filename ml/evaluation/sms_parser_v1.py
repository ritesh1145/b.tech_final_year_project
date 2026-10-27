"""FROZEN COPY of backend/services/sms_parser.py before the v2 fixes (used only by parser_eval.py for before/after)."""
import re
from schemas import ParsedSMS

AMOUNT_RE = re.compile(r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)", re.I)
VPA_RE = re.compile(r"\b[\w.\-]{2,}@[a-z][a-z0-9]{1,}\b", re.I)
URL_RE = re.compile(r"(https?://|www\.|bit\.ly|tinyurl|\.apk|\.xyz|\b\d{1,3}(\.\d{1,3}){3}\b)", re.I)
PHONE_RE = re.compile(r"(?<![\d.])(\+91)?[6-9]\d{9}(?!\d)")
URGENCY = [(5, ["blocked immediately", "disconnected tonight"]),
           (4, ["expired", "within 24 hours", "suspended"]),
           (3, ["within 30 mins", "urgent", "expires"]),
           (2, ["avoid late fee", "due in", "is due on"])]


def urgency(text: str) -> int:
    t = text.lower()
    for score, kws in URGENCY:
        if any(k in t for k in kws):
            return score
    return 1


def txn_type(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["request", "collect", "enter upi pin to receive"]):
        return "request"
    if any(k in t for k in ["debited", "paid", "sent"]):
        return "debit"
    if any(k in t for k in ["credited", "received"]):
        return "credit"
    if any(k in t for k in ["kyc", "blocked", "suspended", "verify"]):
        return "alert"
    return "unknown"


def parse_sms(text: str) -> ParsedSMS:
    amount = None
    m = AMOUNT_RE.search(text)
    if m:
        amount = float(m.group(1).replace(",", "").rstrip("."))
    v = VPA_RE.search(text)
    return ParsedSMS(
        amount=amount,
        vpa=v.group(0).lower() if v else None,
        txn_type=txn_type(text),
        contains_url_or_phone=int(bool(URL_RE.search(text) or PHONE_RE.search(text))),
        urgency_score=urgency(text),
    )
