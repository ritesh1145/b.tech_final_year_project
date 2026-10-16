"""
rules.py - layer 1 of the categoriser. Rules are very precise, so when one matches it wins
over the classifier (guide, Phase 5.1).

Each rule only uses what is known at check time: the SMS text, its sender header, the parsed
fields and, in full-context mode, the user's recent activity (g_user_txn_count_10min).
"""
import re
from typing import Optional

KYC_RE = re.compile(r"kyc|blocked|suspended|verify|pan not linked|disconnected|expired", re.I)
REMOTE_APP_RE = re.compile(r"anydesk|teamviewer|quicksupport|screen ?share|airdroid", re.I)
CREDIT_RE = re.compile(r"credited|received", re.I)
COLLECT_RE = re.compile(r"payment request|request from|approve|enter upi pin to receive|collect", re.I)
BANK_HEADER_RE = re.compile(r"[A-Z]{2}-[A-Z]{4,9}")


def apply_rules(text: str, contains_url_or_phone: int, sender_header: Optional[str] = None,
                recent_txn_10min: Optional[float] = None):
    """Returns (category, reason) for the first matching rule, or (None, None)."""
    if COLLECT_RE.search(text):
        return "C1", "It is a collect request: you never need your PIN to receive money"
    if CREDIT_RE.search(text) and sender_header and not BANK_HEADER_RE.fullmatch(sender_header):
        return "C2", "A 'money credited' SMS that did not come from a bank sender ID"
    if contains_url_or_phone and KYC_RE.search(text):
        return "C3", "Link or phone number together with KYC / account-blocked wording"
    if REMOTE_APP_RE.search(text):
        return "C6", "Mentions a remote-access app"
    if recent_txn_10min is not None and recent_txn_10min >= 2:
        return "C6", f"{int(recent_txn_10min)} other payments from this account in the last 10 minutes"
    return None, None
