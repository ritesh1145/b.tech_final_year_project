"""
sms_features.py - features of the SMS checker v2 (message-level: is this text a scam?), shared by training
(ml/sms/train_sms_model.py) and the API (backend/services/ml_service.py), so live = offline.

Changes from the v1 text features (docs/results_sms_v2.md):
  - removed: message length, raw amount and "no payee"; they described the generator's templates, not scams
  - added: money direction (debit / credit), OTP / notice, bank reference, masked account, "not you? call",
           personal mobile vs toll-free number, suspicious vs official link, asks to share OTP / PIN,
           PIN "to receive", "sent by mistake / return", prize / job / loan wording, sender type
  - kept: urgency, request / refund wording, scam-looking payee handle, log amount (weak on its own, because
          the training corpus draws the same wide amounts for both labels)

safe_reason() is the rule layer in front of the model: a standard bank alert or an OTP message with none of the
scam signals is capped at Low (with a plain reason). Its effect on scam recall is reported in the results file.
"""
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "backend", ROOT / "backend" / "services"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import sms_parser as P  # noqa: E402  (the same parser the API uses)

OFFICIAL = ["sbi.co.in", "onlinesbi.sbi", "hdfcbank.com", "hdfcbk.io", "icicibank.com", "axisbank.com", "kotak.com",
            "pnbindia.in", "bankofbaroda.in", "canarabank.com", "unionbankofindia.co.in", "idfcfirstbank.com",
            "phon.pe", "phonepe.com", "paytm.com", "gpay.app.goo.gl", "npci.org.in", "irctc.co.in", "amazon.in",
            "flipkart.com", "cybercrime.gov.in", "uidai.gov.in", "incometax.gov.in"]
SHORTENERS = r"bit\.ly|tinyurl|rb\.gy|cutt\.ly|t\.ly|is\.gd|goo\.gl|wa\.me|t\.me|shorturl|tiny\.cc"
ODD_TLD = r"\.(?:xyz|top|online|site|info|link|club|co|live|icu|buzz|shop)\b"
LINK_RE = re.compile(r"(?:https?://|www\.)\S+|\b[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.(?:in|com|co|net|org|link|info|online|site"
                     r"|xyz|top|live|me|ly|gd|io|sbi|pe|club|icu|buzz|shop)(?:/\S*)?", re.I)
MOBILE_RE = re.compile(r"(?<![\d.])(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?![\d@])")
TOLLFREE_RE = re.compile(r"\b1800[\s-]?\d{3}[\s-]?\d{3,4}\b|\b1860[\s-]?\d{3}[\s-]?\d{4}\b|\b1800 \d{4}\b")
REF_RE = re.compile(r"\b(?:upi\s*)?(?:ref|rrn|txn\s*id|transaction id|upi)\b[\w\s.:#/-]{0,12}?\d{10,12}\b", re.I)
MASK_RE = re.compile(r"(?:a/?c|acct|account|card)[^\n]{0,20}?(?:x{2,}|\*{1,}|\.{3})\s*\d{3,4}|\b(?:xx|\*\*)\d{4}\b", re.I)
NOT_YOU = re.compile(r"not\s+(?:you|u)\b|not done by you|if this was not you|block\s+upi|sms block", re.I)
DONT_SHARE = re.compile(r"(?:do\s*not|don'?t|never)\s+(?:share|disclose)|otps? are secret", re.I)
OTP_MSG = re.compile(r"\botp\b|one time password", re.I)
ASK_SHARE = re.compile(r"(?:share|reply with|forward|tell|send)\s+(?:the\s+|your\s+|us\s+the\s+|it\s+)?(?:otp|pin|upi pin|cvv)"
                       r"|(?:otp|pin)[^.]{0,30}(?:for verification|to (?:our|the) (?:agent|executive|officer))|forward it", re.I)
PIN_RECEIVE = re.compile(r"(?:pin|approve|accept|scan)[^.]{0,40}\b(?:to (?:receive|get|claim)|receive your|get the money)", re.I)
MISTAKE = re.compile(r"by mistake|galti se|wapas|send it back|return it|kindly return", re.I)
PRIZE = re.compile(r"\b(?:won|winner|lucky draw|lottery|kbc|congratulations|congrats|claim|free gift|redeem)\b", re.I)
JOB_LOAN = re.compile(r"part time|work from home|daily profit|guaranteed returns|trading group|task commission|"
                      r"instant loan|pre-approved loan|processing fee|registration fee|delivery charge|clearance fee", re.I)
THREAT = re.compile(r"blocked|suspended|deactivated|frozen|disconnected|band ho|will be closed|penalty", re.I)
KYC = re.compile(r"\bkyc\b|\bpan\b|aadhaar|verify|verification|update (?:your )?details", re.I)
CALL_PERSON = re.compile(r"(?:call|contact|whatsapp)\s+(?:our\s+)?(?:officer|executive|agent|customer care|support desk|us)?\s*(?:on|at)?\s*\+?\d", re.I)
SCAM_HANDLE = ["refund", "winprize", "secure", "kyc", "cashback", "lottery", "verify", "support", "helpdesk", "reward",
               "claim", "bonus", "loan", "care", "electricity", "prize"]

FEATURES = ["s_log_amount", "s_has_amount", "s_is_debit", "s_is_credit", "s_is_request", "s_alert_wording",
            "s_is_otp", "s_dont_share", "s_has_bank_ref", "s_has_masked_acct", "s_has_not_you", "s_urgency",
            "s_link_any", "s_link_suspicious", "s_link_official", "s_mobile_number", "s_tollfree", "s_asks_share",
            "s_pin_word", "s_pin_to_receive", "s_request_word", "s_refund_word", "s_mistake_return", "s_prize",
            "s_job_loan", "s_threat", "s_kyc", "s_call_person", "s_vpa_present", "s_vpa_scam_word",
            "s_sender_bank", "s_sender_phone", "s_sender_lookalike"]


def _links(text: str):
    t = P.VPA_RE.sub(" ", text)
    out = []
    for m in LINK_RE.finditer(t):
        s = m.group(0).lower().rstrip(".,)")
        if re.fullmatch(r"[\d.]+", s) or re.fullmatch(r"(?:rs|inr)\.?\d*", s):
            continue
        out.append(s)
    return out


def _official(link: str) -> bool:
    host = re.sub(r"^(?:https?://)?(?:www\.)?", "", link).split("/")[0]
    return any(host == d or host.endswith("." + d) for d in OFFICIAL)


def _sender(sender):
    s = (sender or "").strip()
    if not s:
        return 0, 0, 0
    if re.fullmatch(r"\+?\d[\d\s-]{6,}", s):
        return 0, 1, 0
    m = re.fullmatch(r"[A-Z]{2}-([A-Z]{6})(?:-[A-Z])?", s.upper())
    if m:
        lookalike = bool(re.search(r"INF|KYC|UPD|REWARD|ALT|OFFER|CARE|HELP", m.group(1)))
        return int(not lookalike), 0, int(lookalike)
    return 0, 0, 1


def features(text: str, sender=None, parsed=None) -> dict:
    parsed = parsed or P.parse_sms(text)
    t = text.lower()
    clean = P._clean(text)
    links = _links(text)
    sus = [l for l in links if not _official(l) and (re.search(SHORTENERS, l) or re.search(ODD_TLD, l) or l.startswith("http")
                                                      or re.search(r"\d+\.\d+\.\d+\.\d+|\.apk|-", l))]
    off = [l for l in links if _official(l)]
    amt = parsed.amount or 0.0
    vpa = (parsed.vpa or "").lower()
    tt = parsed.txn_type
    sb, sp, sl = _sender(sender)
    no_tf = TOLLFREE_RE.sub(" ", text)
    return {
        "s_log_amount": math.log1p(amt), "s_has_amount": int(parsed.amount is not None),
        "s_is_debit": int(tt == "debit"), "s_is_credit": int(tt == "credit"), "s_is_request": int(tt == "request"),
        "s_alert_wording": int(tt == "alert"), "s_is_otp": int(bool(OTP_MSG.search(t))),
        "s_dont_share": int(bool(DONT_SHARE.search(t))), "s_has_bank_ref": int(bool(REF_RE.search(text))),
        "s_has_masked_acct": int(bool(MASK_RE.search(text))), "s_has_not_you": int(bool(NOT_YOU.search(t))),
        "s_urgency": parsed.urgency_score, "s_link_any": int(bool(links)), "s_link_suspicious": int(bool(sus)),
        "s_link_official": int(bool(off)), "s_mobile_number": int(bool(MOBILE_RE.search(P.VPA_RE.sub(" ", no_tf)))
                                                                   and not re.search(r"sms\s+block", t)),
        "s_tollfree": int(bool(TOLLFREE_RE.search(text))), "s_asks_share": int(bool(ASK_SHARE.search(t))),
        "s_pin_word": int(bool(re.search(r"\bpin\b", clean))), "s_pin_to_receive": int(bool(PIN_RECEIVE.search(t))),
        "s_request_word": int(bool(re.search(r"request|approve|accept|collect", clean))),
        "s_refund_word": int(bool(re.search(r"refund|cashback|reward|bonus", clean))),
        "s_mistake_return": int(bool(MISTAKE.search(t))), "s_prize": int(bool(PRIZE.search(clean))),
        "s_job_loan": int(bool(JOB_LOAN.search(t))), "s_threat": int(bool(THREAT.search(clean))),
        "s_kyc": int(bool(KYC.search(clean))), "s_call_person": int(bool(CALL_PERSON.search(no_tf))),
        "s_vpa_present": int(parsed.vpa is not None), "s_vpa_scam_word": int(any(w in vpa for w in SCAM_HANDLE)),
        "s_sender_bank": sb, "s_sender_phone": sp, "s_sender_lookalike": sl,
    }


SCAM_SIGNALS = ["s_link_suspicious", "s_asks_share", "s_pin_to_receive", "s_mistake_return", "s_prize", "s_job_loan",
                "s_call_person", "s_vpa_scam_word", "s_sender_phone", "s_sender_lookalike", "s_alert_wording",
                "s_is_request"]


def safe_reason(f: dict):
    """Plain reason if the SMS is a standard bank / app message with no scam signal, else None."""
    if any(f[k] for k in SCAM_SIGNALS) or f["s_urgency"] >= 3 or (f["s_threat"] and f["s_kyc"]):
        return None
    if f["s_is_otp"] and f["s_dont_share"]:
        return "Standard OTP message that tells you not to share it"
    if (f["s_is_debit"] or f["s_is_credit"]) and (f["s_has_bank_ref"] or f["s_has_masked_acct"]):
        return "Standard bank transaction alert (reference number or masked account, no link or request)"
    return None


LABELS = {
    "s_log_amount": "Amount (log scale)", "s_has_amount": ("Has a payment amount", "No payment amount"),
    "s_is_debit": ("Reports money sent / debited", "Not a debit alert"),
    "s_is_credit": ("Reports money received / credited", "Not a credit alert"),
    "s_is_request": ("Is a payment request", "Not a payment request"),
    "s_alert_wording": ("Threat / prize / account-alert wording", "No threat or prize wording"),
    "s_is_otp": ("Is an OTP message", "Not an OTP message"),
    "s_dont_share": ("Tells you not to share OTP / PIN", "No 'do not share' warning"),
    "s_has_bank_ref": ("Has a bank / UPI reference number", "No bank reference number"),
    "s_has_masked_acct": ("Shows a masked account (XX1234)", "No masked account number"),
    "s_has_not_you": ("Has the bank's 'Not you? Call' line", "No 'Not you?' line"),
    "s_urgency": "Urgency level", "s_link_any": ("Contains a link", "No link"),
    "s_link_suspicious": ("Contains a suspicious link (short link or fake site)", "No suspicious link"),
    "s_link_official": ("Link to an official bank / app site", "No official link"),
    "s_mobile_number": ("Gives a personal mobile number", "No personal mobile number"),
    "s_tollfree": ("Gives a toll-free bank number", "No toll-free number"),
    "s_asks_share": ("Asks you to share OTP / PIN", "Does not ask for OTP / PIN"),
    "s_pin_word": ("Mentions a PIN", "Does not mention a PIN"),
    "s_pin_to_receive": ("Says to approve / enter PIN to RECEIVE money", "No 'PIN to receive' trick"),
    "s_request_word": ("Asks you to approve / accept", "No approve / accept wording"),
    "s_refund_word": ("Mentions refund / cashback / reward", "No refund or reward wording"),
    "s_mistake_return": ("Says money was sent by mistake, asks to return", "No 'sent by mistake' story"),
    "s_prize": ("Prize / lottery / claim wording", "No prize wording"),
    "s_job_loan": ("Job, investment, loan or fee offer", "No job / loan / fee offer"),
    "s_threat": ("Threatens block / suspension / disconnection", "No threat"),
    "s_kyc": ("Asks for KYC / PAN / verification", "No KYC or verification request"),
    "s_call_person": ("Asks you to call / WhatsApp a person", "Does not ask you to call a person"),
    "s_vpa_present": ("Names a UPI id", "No UPI id"),
    "s_vpa_scam_word": ("UPI id looks like a scam handle", "UPI id looks ordinary"),
    "s_sender_bank": ("Sent from a registered bank / app sender", "Not from a registered bank sender"),
    "s_sender_phone": ("Sent from a personal phone number", "Not from a phone number"),
    "s_sender_lookalike": ("Sender id imitates a bank / service", "Sender id does not imitate a bank"),
}


def describe(f: str, val: float) -> str:
    lab = LABELS.get(f, f)
    if isinstance(lab, tuple):
        return lab[0] if val >= 0.5 else lab[1]
    if f == "s_log_amount":
        return "No amount" if val == 0 else f"Amount: Rs {math.expm1(val):,.0f}"
    if f == "s_urgency":
        return f"Urgency level {val:.0f} of 5"
    return f"{lab}: {val:g}"
