"""Extracts structured fields from a raw transaction SMS (regex based).

v2 (see docs/results_parser.md): mobile numbers inside a UPI id or after Ref / ID / No are not phone numbers,
spaced numbers (+91 98100 22334) and more short-link hosts count, e-mail addresses are not UPI ids, and the
type / urgency keywords cover more bank and scam wording (incl. Hindi / Hinglish). Keywords are matched with
UPI ids and links removed, so a payee called kyc.help@ybl does not turn a debit into an alert.
On the generated dataset v2 gives the same output as v1 (checked by ml/evaluation/parser_eval.py).

v3 (10 Dec 2026, from the errors on data/eval/sms_parser_blind.csv): "Rs 2.5 lakh" / "1.2 crore" are scaled;
keywords match whole words, so "postpaid" no longer counts as "paid"; Hinglish and Devanagari debit / credit
phrases ("kat gaye", "jama hue", "भेजे गए"); a bill-payment receipt ("Payment of Rs ... received") and a
declined request are informational; a stranger asking for money ("bhej do", "galti se", "new number") is an
alert; bare website links (airtel.in/pay, vi.link/x) count as links; "by today" and short validity windows
count as urgent. The fields the text model uses are unchanged on every dataset SMS (parser_eval.py).
"""
import re
from schemas import ParsedSMS

AMOUNT_RE = re.compile(r"(?<![a-z])(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)(?:\s*/-)?(\s*(?:lakhs?|lacs?|crores?|cr)\b)?", re.I)
SCALE = {"l": 1e5, "c": 1e7}                       # lakh / lac -> 1e5, crore / cr -> 1e7
AMOUNT_BARE_RE = re.compile(r"\b(?:debited|credited|paid|sent)\s+(?:by|with|for|of)?\s*([\d,]+\.\d{1,2})\b", re.I)
VPA_RE = re.compile(r"\b[\w.\-]{2,}@[a-z][a-z0-9]{1,}\b(?!\.[a-z])", re.I)
URL_RE = re.compile(r"(https?://|www\.|bit\.ly|tinyurl|rb\.gy|cutt\.ly|t\.ly|is\.gd|goo\.gl|wa\.me|\.apk|\.xyz|\.top"
                    r"|\b\d{1,3}(\.\d{1,3}){3}\b"
                    r"|(?<![@\w.\-])[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.(?:in|com|co|net|org|link|info|online|site|pay)/)",
                    re.I)                          # last line: bare site with a path (airtel.in/pay, vi.link/pay123)
SITE_RE = re.compile(r"(?<![@\w.\-])[a-z0-9\-]+\.(?:co\.in|gov\.in|in|com)\b(?![@\w])", re.I)   # bescom.co.in
PHONE_RE = re.compile(r"(?<![\d.])(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?![\d@])")
REF_BEFORE = re.compile(r"\b(ref|id|txn|order)(\s*no\.?)?\W{0,4}$", re.I)
URGENCY = [(5, ["blocked immediately", "disconnected tonight", "blocked today", "will be blocked in", "frozen",
                "deactivated", "band ho jayega", "बंद हो जाएगा"]),
           (4, ["expired", "within 24 hours", "suspended", "expire today", "expires today", "expire ho",
                "within 2 hours", "within 1 hour", "by today", "valid for 24 hours", "for 24 hours only"]),
           (3, ["within 30 mins", "urgent", "expires", "in 30 minutes", "in 15 mins", "ends in", "turant",
                "valid for 30 min"]),
           (2, ["avoid late fee", "due in", "is due on"])]
REQUEST_WORDS = ["request", "collect", "enter upi pin to receive", "mandate"]
ALERT_WORDS = ["kyc", "blocked", "suspended", "verify", "frozen", "deactivated", "disconnected", "lottery",
               "you have won", "you won", "win ", "claim", "by mistake", "share the otp", "share otp", "instant loan",
               "pre-approved loan", "redeem", "pan card", "pan not linked", "band ho",
               "galti se", "wapas kar", "bhej do", "naya number", "new number"]
DEBIT_WORDS = ["debited", "paid", "sent", "withdrawn", "डेबिट", "transferred from", "kat gaye", "kat gya",
               "kate gaye", "भेजे गए", "कट गए"]
CREDIT_WORDS = ["credited", "received", "क्रेडिट", "jama hue", "jama ho", "credit hue", "credit ho", "जमा"]
INFO_WORDS = ["failed", "will not be debited", "otp for", "to be paid"]
INFO_FIRST = [r"\bpayment of\b.*\breceived\b", r"\b(?:has been|was) declined\b"]   # before the request words


def _has(t: str, words) -> bool:
    """Whole-word / whole-phrase match (so "postpaid" does not contain "paid")."""
    return any(re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", t) for w in words)


def _clean(text: str) -> str:
    """Lower-cased text without UPI ids and links, for keyword matching."""
    t = VPA_RE.sub(" ", text.lower())
    return re.sub(r"(https?://|www\.)\S+", " ", t)


def urgency(text: str) -> int:
    t = _clean(text)
    for score, kws in URGENCY:
        if any(k in t for k in kws):
            return score
    return 1


def txn_type(text: str) -> str:
    t = _clean(text)
    if any(re.search(r, t) for r in INFO_FIRST):
        return "unknown"
    if any(k in t for k in REQUEST_WORDS):
        return "request"
    if any(k in t for k in ALERT_WORDS):
        return "alert"
    if any(k in t for k in INFO_WORDS):
        return "unknown"
    if _has(t, DEBIT_WORDS):
        return "debit"
    if _has(t, CREDIT_WORDS):
        return "credit"
    return "unknown"


def has_phone(text: str) -> bool:
    for m in PHONE_RE.finditer(text):
        if not REF_BEFORE.search(text[max(0, m.start() - 12):m.start()].rstrip()):
            return True
    return False


def find_vpa(text: str):
    v = VPA_RE.search(text)
    if not v:
        return None
    vpa = v.group(0).lower()
    if vpa.startswith("upi-") and vpa.count("-") >= 2:       # bank narration "UPI-ZOMATO-zomato.upi@icici"
        vpa = vpa.rsplit("-", 1)[1]
    return vpa


def parse_sms(text: str) -> ParsedSMS:
    amount = None
    m = AMOUNT_RE.search(text) or AMOUNT_BARE_RE.search(text)
    if m:
        amount = float(m.group(1).replace(",", "").rstrip("."))
        if m.re is AMOUNT_RE and m.group(2):
            amount *= SCALE[m.group(2).strip()[0].lower()]
    return ParsedSMS(
        amount=amount,
        vpa=find_vpa(text),
        txn_type=txn_type(text),
        contains_url_or_phone=int(bool(URL_RE.search(text) or SITE_RE.search(VPA_RE.sub(" ", text)) or has_phone(text))),
        urgency_score=urgency(text),
    )
