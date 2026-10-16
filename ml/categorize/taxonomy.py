"""
taxonomy.py - the C1-C9 fraud types from the project guide, and how our 6 generator
scenarios map onto them.

Our dataset (ml/generate_v2.py) has 6 fraud scenarios, not the guide's 9 types, so each row
gets a fraud_type derived from its scenario (and, for mule fan-in, from what the victim saw):

| Scenario           | fraud_type | Why                                                          |
|--------------------|------------|--------------------------------------------------------------|
| Mule Fan-In        | C1 or C8   | C1 when the victim got a collect / "enter PIN to receive" SMS |
|                    |            | (that is the scam they fell for), otherwise C8 mule network   |
| Phishing           | C3         | KYC / blocked-account SMS with a link or phone number          |
| Stealth Fraud      | C4         | one ordinary-looking payment to a new personal payee           |
| Rapid Burst        | C6         | several debits within minutes = account takeover               |
| Shared-Device Ring | C6         | one fraud device operating several victims' accounts           |
| Probe Then Drain   | C9         | a tiny test debit followed by an unusually large drain          |

C2 (fake payment proof), C5 (QR swap) and C7 (investment / job scam) are not generated yet;
C2 is still caught by a rule, and all nine have playbook advice.
"""
import re

NAMES = {
    "C1": "Collect-request scam",
    "C2": "Fake payment proof",
    "C3": "Phishing / KYC scam",
    "C4": "Impersonation",
    "C5": "QR code swap",
    "C6": "Account takeover",
    "C7": "Investment / job scam",
    "C8": "Mule network",
    "C9": "High-value anomaly",
}

COLLECT_RE = re.compile(r"payment request|request from|approve|enter upi pin to receive|collect", re.I)

SCENARIO_TO_TYPE = {
    "Phishing": "C3",
    "Stealth Fraud": "C4",
    "Rapid Burst": "C6",
    "Shared-Device Ring": "C6",
    "Probe Then Drain": "C9",
}


def fraud_type(scenario: str, sms_text: str) -> str:
    """fraud_type label for one row ('none' for legitimate rows)."""
    if scenario == "Mule Fan-In":
        return "C1" if COLLECT_RE.search(sms_text) else "C8"
    return SCENARIO_TO_TYPE.get(scenario, "none")
