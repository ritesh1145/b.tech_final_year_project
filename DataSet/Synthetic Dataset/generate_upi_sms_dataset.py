#!/usr/bin/env python3
"""
Synthetic Indian UPI / Banking SMS fraud dataset generator
==========================================================

Produces a 13-column CSV designed for training and SHAP-based explainability
of an SMS fraud-detection model.

Design principles
-----------------
1. Heuristic feature columns (is_night_transaction, is_high_amount, is_new_vpa,
   contains_url_or_phone, urgency_score) are DERIVED from the generated text /
   metadata, never hand-set. This keeps labels honest and prevents leakage.
2. Scenario design deliberately BREAKS 1:1 feature<->label correlation:
     - legit high-value (rent/hospital)        -> is_high_amount=1, is_fraud=0
     - legit late-night (medical/food)         -> is_night=1,       is_fraud=0
     - legit P2P & new billers                 -> is_new_vpa=1,     is_fraud=0
     - subtle micro-debit fraud                -> is_high_amount=0, is_fraud=1
     - high-value drains (genuine-looking SMS) -> contains_url=0,   is_fraud=1
     - collect/cashback scams                  -> low urgency,      is_fraud=1
3. Text/syntactic realism: varied currency notation, timestamp formats, UPI
   reference styles, comma grouping (Indian lakh system) and DLT sender headers.

Usage:  python generate_upi_sms_dataset.py -n 2500 -o upi_sms_fraud_dataset.csv
"""

import argparse
import csv
import os
import random
import re

# ---------------------------------------------------------------------------
# 1. REFERENCE REGISTRIES
# ---------------------------------------------------------------------------

# Pre-approved / trusted merchant registry  -> is_new_vpa = 0
TRUSTED_VPAS = {
    "swiggy@icici", "zomato@hdfc", "tataneu@hdfc", "reliance.retail@axis",
    "dmart@sbi", "uber@paytm", "apollo@icici", "amazonpay@apl",
    "flipkart@axis", "bigbasket@ybl", "myntra@hdfc", "netflix@hdfc",
    "irctc@sbi", "jiomart@ybl", "starbucks@hdfc", "croma@axis",
    "bookmyshow@icici", "ola@paytm", "medplus@icici", "cred.club@axis",
    "indianoil@hdfc", "hpcl@sbi", "airtel@icici", "tanishq@hdfc",
}

# Trusted merchant display-name -> vpa
MERCHANTS = {
    "Swiggy": "swiggy@icici", "Zomato": "zomato@hdfc", "Tata Neu": "tataneu@hdfc",
    "Reliance Retail": "reliance.retail@axis", "DMart": "dmart@sbi",
    "Uber": "uber@paytm", "Apollo Pharmacy": "apollo@icici",
    "Amazon Pay": "amazonpay@apl", "Flipkart": "flipkart@axis",
    "BigBasket": "bigbasket@ybl", "Myntra": "myntra@hdfc",
    "IRCTC": "irctc@sbi", "JioMart": "jiomart@ybl", "Croma": "croma@axis",
    "BookMyShow": "bookmyshow@icici", "Ola": "ola@paytm",
    "MedPlus": "medplus@icici", "Starbucks": "starbucks@hdfc",
}

# Legit personal P2P VPAs -- valid but NOT in trusted registry -> is_new_vpa = 1
P2P_NAMES = [
    ("Rahul", "rahul98@okaxis"), ("Priya", "priya.sharma@oksbi"),
    ("Amit", "amit123@okhdfcbank"), ("Sneha", "sneha.r@okicici"),
    ("Vikram", "vikram.singh@ybl"), ("Anjali", "anjali_92@okaxis"),
    ("Rohit", "rohit.k@paytm"), ("Deepa", "deepa2020@oksbi"),
    ("Karan", "karan.m@okhdfcbank"), ("Neha", "neha.gupta@ybl"),
    ("Arjun", "arjun99@okaxis"), ("Pooja", "pooja.j@okicici"),
]

# Suspicious / fraudulent VPAs -> is_new_vpa = 1
FRAUD_VPAS = [
    "refunddesk@upi", "winprize@okaxis", "securedept@ybl", "kycupdate@upi",
    "cashback.reward@paytm", "lottery2024@okaxis", "quickrefund@ybl",
    "verify.now@upi", "sbi.support@okaxis", "helpdesk.upi@ybl",
    "prize.claim@paytm", "olxbuyer@okhdfcbank", "electricity.bill@upi",
    "reward5000@ybl", "instantrefund@okaxis", "accountsafe@upi",
]

# Bank profiles: DLT-style headers + genuine toll-free numbers
BANKS = {
    "HDFC":  {"short": "HDFC Bank",  "headers": ["AD-HDFCBK", "VK-HDFCBK", "JD-HDFCBK"], "tollfree": "18002586161"},
    "SBI":   {"short": "SBI",        "headers": ["VK-SBIUPI", "AD-SBIINB", "JM-SBIBNK"], "tollfree": "18001234"},
    "ICICI": {"short": "ICICI Bank", "headers": ["BZ-ICICIB", "AD-ICICIB", "VM-ICICIT"], "tollfree": "18001080"},
    "AXIS":  {"short": "Axis Bank",  "headers": ["BP-AXISBK", "AD-AXISBK", "VK-AXISBK"], "tollfree": "18604195555"},
    "PNB":   {"short": "PNB",        "headers": ["MD-PNBSMS", "AD-PNBUPI"],              "tollfree": "18001802222"},
    "KOTAK": {"short": "Kotak Bank", "headers": ["AD-KOTAKB", "VK-KOTAKB"],             "tollfree": "18602662666"},
    "PAYTM": {"short": "Paytm Bank", "headers": ["IM-PAYTM", "VK-PAYTMB"],              "tollfree": "18001204321"},
}

# Fraud senders: spoofed-looking alphanumeric IDs + raw 10-digit / long numbers
FRAUD_SENDERS = [
    "VM-KYCVER", "AX-UPIBLK", "TX-REFUND", "BT-543219", "VK-VERIFY",
    "AD-UPDATE", "IZ-SBIKYC", "QP-ALERT7", "VM-PANUPD", "AX-847210",
    "918273645012", "917829301923", "8123456780", "9988776655",
    "7005432190", "6291837465", "9871203344", "8007654321",
]

PHISH_URLS = [
    "http://bit.ly/sbi-kyc", "http://tinyurl.com/upi-verify",
    "https://hdfc-kyc.xyz/update", "http://192.168.10.45/login",
    "http://icici-secure.online/kyc", "www.pan-update.link",
    "https://verify-account.top/pay", "http://sbi-rewards.club/claim.apk",
    "https://npci-refund.site", "http://kyc-upi.info/verify.apk",
]

FRAUD_MOBILES = ["9871203344", "8123456780", "7005432190",
                 "9988776655", "6291837465", "8007654321", "7439021856"]

# Currency notations (mix of spacing styles)
CUR = ["Rs.", "Rs ", "INR ", "₹", "INR", "Rs"]

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# ---------------------------------------------------------------------------
# 2. URGENCY + URL/PHONE DETECTION  (features derived from text)
# ---------------------------------------------------------------------------

URGENCY_T3 = ["immediately", "within 24 hours", "within 2 hours", "tonight",
              "blocked", "block", "suspended", "suspend", "deactivat",
              "expire", "on hold", "last chance", "act now", "urgent",
              "seized", "frozen", "disconnected", "permanently"]
URGENCY_T2 = ["verify", "update now", "re-verify", "reactivate", "pending",
              "avoid", "penalty", "before due", "complete kyc", "confirm",
              "failure", "cancel", "restore", "restricted"]
URGENCY_T1 = ["congratulations", "won", "prize", "lottery", "cashback",
              "claim", "reward", "winner", "bonus"]

URL_RE = re.compile(
    r"(https?://|www\.|bit\.ly|tinyurl|t\.co/|goo\.gl|rebrand\.ly|"
    r"\.apk\b|\b\d{1,3}(?:\.\d{1,3}){3}\b|"
    r"[a-z0-9\-]+\.(?:xyz|top|info|link|online|site|club|live))",
    re.IGNORECASE)
# 10-digit Indian mobile (unverified callback). Toll-free 1800/1860 numbers
# start with '1' and are 8/11 digits, so they never match this pattern.
MOBILE_RE = re.compile(r"\b[6-9]\d{9}\b")


def urgency_score(text: str) -> int:
    """1..5 panic/urgency scale derived from keyword tiers."""
    t = text.lower()
    score = 1
    if any(w in t for w in URGENCY_T3):
        score += 2
    if any(w in t for w in URGENCY_T2):
        score += 1
    if any(w in t for w in URGENCY_T1):
        score += 1
    return min(score, 5)


def contains_url_or_phone(text: str) -> int:
    return 1 if (URL_RE.search(text) or MOBILE_RE.search(text)) else 0


# ---------------------------------------------------------------------------
# 3. FORMATTING HELPERS (syntactic realism)
# ---------------------------------------------------------------------------

def indian_group(n: int) -> str:
    """Group an integer using the Indian lakh/crore comma system: 150000 -> 1,50,000."""
    s = str(int(n))
    if len(s) <= 3:
        return s
    last3, rest = s[-3:], s[:-3]
    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.insert(0, rest)
    return ",".join(parts) + "," + last3


def fmt_amount(amt: float) -> str:
    """Render an amount with a randomly chosen currency notation and comma style."""
    cur = random.choice(CUR)
    intpart = int(amt)
    is_int = (amt == intpart)
    if is_int and random.random() < 0.5:
        num = indian_group(intpart) if random.random() < 0.6 else str(intpart)
    else:
        dec = f"{amt:.2f}".split(".")[1]
        num = (indian_group(intpart) + "." + dec) if random.random() < 0.6 else f"{amt:.2f}"
    return cur + num


def fmt_time(hour: int) -> str:
    mn, sc = random.randint(0, 59), random.randint(0, 59)
    style = random.randint(0, 4)
    if style == 0:
        return f"{hour:02d}:{mn:02d}:{sc:02d}"
    if style == 1:
        h12 = hour % 12 or 12
        return f"{h12:02d}:{mn:02d} {'AM' if hour < 12 else 'PM'}"
    if style == 2:
        return f"{hour:02d}:{mn:02d}"
    if style == 3:
        h12 = hour % 12 or 12
        return f"{h12}:{mn:02d} {'AM' if hour < 12 else 'PM'}"
    return f"{hour:02d}:{mn:02d}"


def fmt_date() -> str:
    d, m = random.randint(1, 28), random.randint(1, 12)
    style = random.randint(0, 3)
    if style == 0:
        return f"{d:02d}-{MONTHS[m-1]}-24"
    if style == 1:
        return f"{d:02d}/{m:02d}/2024"
    if style == 2:
        return f"{d:02d}-{m:02d}-2024"
    return f"{d:02d} {MONTHS[m-1]} 2024"


def gen_ref() -> str:
    style = random.randint(0, 3)
    if style == 0:
        return f"UPI Ref {random.randint(100000000000, 999999999999)}"
    if style == 1:
        return f"Txn ID: AX{random.randint(100000, 999999)}"
    if style == 2:
        return f"Ref No {random.randint(100000000000, 999999999999)}"
    return f"Ref {random.randint(100000000000, 999999999999)}"


def acct() -> str:
    n = random.randint(1000, 9999)
    return random.choice([f"XX{n}", f"XXXX{n}", f"****{n}"])


def bal_str() -> str:
    return random.choice(CUR) + indian_group(random.randint(500, 90000))


def night_hour() -> int:
    return random.choice([22, 23, 0, 1, 2, 3, 4, 5])


def app_from_vpa(vpa: str) -> str:
    if vpa == "None":
        return "Unknown"
    handle = vpa.split("@")[-1]
    if handle in ("okhdfcbank", "okaxis", "oksbi", "okicici"):
        return "GPay"
    if handle in ("ybl", "ibl", "axl"):
        return "PhonePe"
    if handle in ("paytm", "ptyes", "ptaxis", "ptsbi"):
        return "Paytm"
    if handle in ("apl", "yapl"):
        return "AmazonPay"
    if handle == "upi":
        return random.choice(["BHIM", "Unknown"])
    return random.choice(["GPay", "PhonePe", "Paytm", "BHIM", "Cred"])


# ---------------------------------------------------------------------------
# 4. SCENARIO BUILDERS  (each returns the raw fields; flags derived centrally)
# ---------------------------------------------------------------------------

# ---- Group A: Legitimate ----

def build_legit_retail():
    b = BANKS[random.choice(list(BANKS))]
    name, vpa = random.choice(list(MERCHANTS.items()))
    base = random.choice([random.randint(10, 500),
                          random.randint(100, 1500),
                          random.randint(500, 5000)])
    amt = round(base + random.choice([0, 0, 0, 0.50, 0.99]), 2)
    hour = random.randint(7, 22)
    if random.random() < 0.06:            # a few late retail txns break correlation
        hour = random.choice([23, 0, 1])
    app = app_from_vpa(vpa)
    tmpl = random.choice([
        "{a} debited from A/c {ac} on {date} {tm} to {vpa} ({name}). {ref}. Not you? Call {tf}. -{bs}",
        "Dear Customer, {a} paid to {name} ({vpa}) via {app} on {date}. {ref}. -{bs}",
        "Txn Alert: {a} spent at {name} using UPI. A/c {ac} debited on {date} {tm}. {ref}. -{bs}",
        "UPI: {a} debited a/c {ac} to {vpa} on {date}. Avl Bal {bal}. Not you? SMS BLOCK to 567676. -{bs}",
    ])
    text = tmpl.format(a=fmt_amount(amt), ac=acct(), date=fmt_date(), tm=fmt_time(hour),
                       vpa=vpa, name=name, ref=gen_ref(), tf=b["tollfree"],
                       bs=b["short"], app=app, bal=bal_str())
    return dict(sms_text=text, sender_header=random.choice(b["headers"]), amount=float(amt),
                hour=hour, vpa=vpa, app=app,
                fraud_scenario="Legitimate Retail Purchase", is_fraud=0)


def build_legit_high_value():
    b = BANKS[random.choice(list(BANKS))]
    purpose, payee, vpa = random.choice([
        ("rent", "Landlord", "home.rent@okhdfcbank"),
        ("hospital bill", "Fortis Hospital", "fortis@icici"),
        ("electronics", "Croma", "croma@axis"),
        ("tuition fee", "VIT University", "vit.fees@sbi"),
        ("car booking", "Maruti Arena", "maruti.arena@axis"),
        ("jewellery", "Tanishq", "tanishq@hdfc"),
    ])
    amt = float(random.randint(50000, 100000))
    hour = random.randint(9, 20)
    app = app_from_vpa(vpa)
    text = random.choice([
        "Dear Customer, {a} transferred from A/c {ac} to {vpa} ({payee}) on {date} {tm}. {ref}. Call {tf} if not done by you. -{bs}",
        "{a} debited from A/c {ac} towards {purpose} to {payee} ({vpa}) on {date}. {ref}. -{bs}",
        "{a} paid to {payee} ({vpa}) via {app} on {date} {tm}. {ref}. -{bs}",
    ]).format(a=fmt_amount(amt), ac=acct(), vpa=vpa, payee=payee, purpose=purpose,
              date=fmt_date(), tm=fmt_time(hour), ref=gen_ref(), tf=b["tollfree"],
              bs=b["short"], app=app)
    return dict(sms_text=text, sender_header=random.choice(b["headers"]), amount=amt,
                hour=hour, vpa=vpa, app=app,
                fraud_scenario="Legitimate High-Value Transfer", is_fraud=0)


def build_legit_late_night():
    b = BANKS[random.choice(list(BANKS))]
    payee, vpa = random.choice([
        ("Apollo Pharmacy", "apollo@icici"), ("Zomato", "zomato@hdfc"),
        ("Uber", "uber@paytm"), ("1mg", "1mg@axis"), ("Practo", "practo@hdfc"),
        ("City Medical Store", "citymedical@ybl"), ("Swiggy", "swiggy@icici"),
    ])
    amt = float(random.randint(150, 3000))
    hour = night_hour()
    app = app_from_vpa(vpa)
    text = random.choice([
        "{a} paid to {payee} ({vpa}) via {app} at {tm} on {date}. {ref}. -{bs}",
        "{a} debited from A/c {ac} to {vpa} on {date} {tm}. {ref}. Not you? Call {tf}. -{bs}",
    ]).format(a=fmt_amount(amt), payee=payee, vpa=vpa, app=app, tm=fmt_time(hour),
              date=fmt_date(), ref=gen_ref(), ac=acct(), tf=b["tollfree"], bs=b["short"])
    return dict(sms_text=text, sender_header=random.choice(b["headers"]), amount=amt,
                hour=hour, vpa=vpa, app=app,
                fraud_scenario="Legitimate Late-Night Transaction", is_fraud=0)


def build_legit_p2p():
    b = BANKS[random.choice(list(BANKS))]
    name, vpa = random.choice(P2P_NAMES)
    amt = float(random.randint(100, 15000))
    hour = random.randint(8, 22)
    if random.random() < 0.10:
        hour = random.choice([23, 0, 1, 2])
    app = app_from_vpa(vpa)
    text = random.choice([
        "{a} sent to {name} ({vpa}) on {date} {tm}. {ref}. -{bs}",
        "You have paid {a} to {vpa}. {app} {ref}.",
        "{a} debited from A/c {ac} to {vpa} on {date}. {ref}. -{bs}",
    ]).format(a=fmt_amount(amt), name=name, vpa=vpa, date=fmt_date(), tm=fmt_time(hour),
              ref=gen_ref(), ac=acct(), app=app, bs=b["short"])
    return dict(sms_text=text, sender_header=random.choice(b["headers"]), amount=amt,
                hour=hour, vpa=vpa, app=app,
                fraud_scenario="Legitimate P2P Transfer", is_fraud=0)


def build_legit_bill():
    """Legit bill reminder -> mild urgency ('avoid late fee') but NOT fraud."""
    b = BANKS[random.choice(list(BANKS))]
    biller, vpa = random.choice([
        ("Airtel Postpaid", "airtel@icici"), ("BSES Electricity", "bses@hdfc"),
        ("Tata Power", "tatapower@axis"), ("ACT Fibernet", "actfibernet@ybl"),
        ("Jio Postpaid", "jio@ybl"),
    ])
    amt = float(random.randint(200, 4000))
    hour = random.randint(8, 20)
    app = app_from_vpa(vpa)
    text = random.choice([
        "Reminder: Your {biller} bill of {a} is due on {date}. Pay via UPI to avoid late fee. -{bs}",
        "Dear Customer, {biller} bill {a} due {date}. Pay now on {app} to avoid penalty. -{bs}",
    ]).format(biller=biller, a=fmt_amount(amt), date=fmt_date(), bs=b["short"], app=app)
    return dict(sms_text=text, sender_header=random.choice(b["headers"]), amount=amt,
                hour=hour, vpa=vpa, app=app,
                fraud_scenario="Legitimate Bill Reminder", is_fraud=0)


# ---- Group B: Fraud ----

def build_fraud_phishing():
    sender = random.choice(FRAUD_SENDERS)
    url = random.choice(PHISH_URLS)
    mob = random.choice(FRAUD_MOBILES)
    bs = random.choice(["SBI", "HDFC Bank", "ICICI Bank", "Axis Bank", "PNB", "Kotak Bank"])
    hour = random.randint(8, 21)
    if random.random() < 0.15:
        hour = night_hour()
    variants = [
        ("Dear User, Your {bs} A/c will be BLOCKED within 24 hours due to incomplete KYC. Update now: {url} -{bs}", 0.0),
        ("ALERT! Your PAN is not linked to your bank account. A/c will be suspended. Verify immediately {url} or call {mob}.", 0.0),
        ("Your electricity connection will be disconnected TONIGHT due to pending bill of {a}. Pay now {url} Helpline {mob} -BSES", float(random.randint(600, 4000))),
        ("{bs}: {a} debited from your A/c. If this was NOT you, cancel the transaction immediately at {url}", float(random.randint(4000, 45000))),
        ("Dear customer your KYC has expired & account is on hold. Complete e-KYC {url} within 2 hours to avoid deactivation. -{bs}", 0.0),
        ("URGENT: Your {bs} account is suspended due to KYC non-update. Call {mob} immediately to reactivate.", 0.0),
        ("Your account access is temporarily restricted due to suspicious activity. Reply YES to restore or it will be permanently blocked.", 0.0),
        ("Dear customer, your debit card is blocked due to security reasons. Reactivate now: {url}", 0.0),
    ]
    tmpl, amt = random.choice(variants)
    text = tmpl.format(bs=bs, url=url, mob=mob, a=(fmt_amount(amt) if amt else ""))
    return dict(sms_text=text, sender_header=sender, amount=amt, hour=hour,
                vpa="None", app="Unknown",
                fraud_scenario="Phishing/Account Block Scam", is_fraud=1)


def build_fraud_drain():
    """High-value drain: the SMS often looks like a GENUINE bank debit alert.
    Only the suspicious VPA + high amount + night time betray it."""
    vpa = random.choice(FRAUD_VPAS)
    amt = float(random.randint(60000, 190000))
    hour = night_hour()
    if random.random() < 0.6:
        b = BANKS[random.choice(list(BANKS))]
        sender, bs, tf = random.choice(b["headers"]), b["short"], b["tollfree"]
    else:
        sender = random.choice(FRAUD_SENDERS)
        bs = random.choice(["HDFC Bank", "SBI", "Axis Bank"])
        tf = random.choice(["18001234", "18002586161"])
    text = random.choice([
        "{a} debited from A/c {ac} to {vpa} on {date} {tm}. {ref}. -{bs}",
        "Alert: {a} sent to {vpa} via UPI from A/c {ac} on {date} {tm}. {ref}. Not you? Call {tf}. -{bs}",
        "UPI txn of {a} to {vpa} successful. A/c {ac} debited {date} {tm}. {ref}. -{bs}",
    ]).format(a=fmt_amount(amt), ac=acct(), vpa=vpa, date=fmt_date(), tm=fmt_time(hour),
              ref=gen_ref(), tf=tf, bs=bs)
    return dict(sms_text=text, sender_header=sender, amount=amt, hour=hour,
                vpa=vpa, app=app_from_vpa(vpa),
                fraud_scenario="High-Value Unauthorized Drain", is_fraud=1)


def build_fraud_micro():
    """Subtle low-amount fraud designed to slip under high-amount rules."""
    amt = float(random.choice([1, 1, 2, 5, 10, 20, 49, 50, 99, 100, 149, 199, 499]))
    hour = random.randint(0, 23)
    vpa = random.choice(FRAUD_VPAS)
    r = random.random()
    if r < 0.40:                     # autopay mandate + cancellation link
        sender = random.choice(FRAUD_SENDERS)
        text = ("{a} debited from A/c {ac} for UPI AutoPay mandate to {vpa}. {ref}. "
                "To cancel visit {url}").format(a=fmt_amount(amt), ac=acct(), vpa=vpa,
                                                ref=gen_ref(), url=random.choice(PHISH_URLS))
    elif r < 0.70:                   # card authorization probe + callback number
        sender = random.choice(FRAUD_SENDERS)
        text = ("Authorization request of {a} on your card ending {l4}. "
                "If not you, call {mob} now to block.").format(
                    a=fmt_amount(amt), l4=random.randint(1000, 9999),
                    mob=random.choice(FRAUD_MOBILES))
        vpa = "None"
    else:                            # bare ₹1 validity test to a fraud VPA (no url/phone)
        b = BANKS[random.choice(list(BANKS))]
        sender = random.choice(b["headers"] + FRAUD_SENDERS)
        text = "{a} debited from A/c {ac} to {vpa} on {date}. {ref}. -{bs}".format(
            a=fmt_amount(amt), ac=acct(), vpa=vpa, date=fmt_date(),
            ref=gen_ref(), bs=b["short"])
    return dict(sms_text=text, sender_header=sender, amount=amt, hour=hour,
                vpa=vpa, app=app_from_vpa(vpa),
                fraud_scenario="Subtle Low-Amount Fraud", is_fraud=1)


def build_fraud_collect():
    """Reverse-payment / collect-request scam: victim tricked into entering PIN
    to 'receive' money (which actually debits them)."""
    sender = random.choice(FRAUD_SENDERS)
    app = random.choice(["GPay", "PhonePe", "Paytm", "BHIM"])
    amt = float(random.choice([500, 999, 1500, 2000, 4999, 5000, 9999,
                               25000, 50000, 100000, 200000, 500000]))
    hour = random.randint(8, 22)
    vpa = random.choice(FRAUD_VPAS)
    text = random.choice([
        "Congratulations! You have WON {a} cashback. Open {app} & approve the request by entering your UPI PIN to receive. {url}",
        "You have a collect request of {a} from {vpa}. Approve with UPI PIN in {app} to receive your OLX payment.",
        "Your lottery prize of {a} is ready! Accept the payment request & enter UPI PIN to claim now. Call {mob}",
        "Refund of {a} initiated. Accept the collect request from {vpa} & enter your UPI PIN to get the refund.",
        "{a} cashback reward! Approve the {app} request using UPI PIN to credit your account instantly.",
    ]).format(a=fmt_amount(amt), app=app, vpa=vpa,
              url=random.choice(PHISH_URLS), mob=random.choice(FRAUD_MOBILES))
    return dict(sms_text=text, sender_header=sender, amount=amt, hour=hour,
                vpa=vpa, app=app,
                fraud_scenario="Reverse-Payment/Collect Scam", is_fraud=1)


# ---------------------------------------------------------------------------
# 5. ASSEMBLY
# ---------------------------------------------------------------------------

# (builder, relative weight).  Legit ~= 65, Fraud ~= 35.
BUILDERS = [
    (build_legit_retail,     37),
    (build_legit_high_value,  8),
    (build_legit_late_night,  7),
    (build_legit_p2p,         9),
    (build_legit_bill,        4),
    (build_fraud_phishing,   14),
    (build_fraud_drain,       8),
    (build_fraud_micro,       6),
    (build_fraud_collect,     7),
]

COLUMNS = ["sms_text", "sender_header", "amount", "hour", "vpa", "app",
           "is_night_transaction", "is_high_amount", "is_new_vpa",
           "contains_url_or_phone", "urgency_score", "fraud_scenario", "is_fraud"]


def finalize(row: dict) -> dict:
    """Derive the heuristic feature columns from text/metadata."""
    text = row["sms_text"]
    h, amt, vpa = row["hour"], row["amount"], row["vpa"]
    row["is_night_transaction"] = 1 if (h >= 22 or h < 6) else 0
    row["is_high_amount"] = 1 if amt > 50000 else 0
    row["is_new_vpa"] = 0 if vpa == "None" else (0 if vpa in TRUSTED_VPAS else 1)
    row["contains_url_or_phone"] = contains_url_or_phone(text)
    row["urgency_score"] = urgency_score(text)
    return row


def generate(n: int):
    funcs = [b for b, _ in BUILDERS]
    weights = [w for _, w in BUILDERS]
    return [finalize(random.choices(funcs, weights, k=1)[0]()) for _ in range(n)]


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r["sms_text"], r["sender_header"], f'{r["amount"]:.2f}',
                        r["hour"], r["vpa"], r["app"], r["is_night_transaction"],
                        r["is_high_amount"], r["is_new_vpa"], r["contains_url_or_phone"],
                        r["urgency_score"], r["fraud_scenario"], r["is_fraud"]])


def report(rows):
    total = len(rows)
    fraud = sum(r["is_fraud"] for r in rows)
    legit = total - fraud
    print(f"\nTotal rows        : {total}")
    print(f"Legitimate (0)    : {legit}  ({legit/total:.1%})")
    print(f"Fraud (1)         : {fraud}  ({fraud/total:.1%})")

    print("\nScenario breakdown:")
    counts = {}
    for r in rows:
        counts[r["fraud_scenario"]] = counts.get(r["fraud_scenario"], 0) + 1
    for k in sorted(counts, key=lambda x: -counts[x]):
        print(f"  {k:<38} {counts[k]:>5}")

    print("\nCorrelation-breaking checks (no single feature separates the classes):")
    def c(pred): return sum(1 for r in rows if pred(r))
    print(f"  LEGIT with is_high_amount=1        : {c(lambda r: r['is_fraud']==0 and r['is_high_amount']==1)}")
    print(f"  LEGIT with is_night_transaction=1  : {c(lambda r: r['is_fraud']==0 and r['is_night_transaction']==1)}")
    print(f"  LEGIT with is_new_vpa=1            : {c(lambda r: r['is_fraud']==0 and r['is_new_vpa']==1)}")
    print(f"  FRAUD with is_high_amount=0        : {c(lambda r: r['is_fraud']==1 and r['is_high_amount']==0)}")
    print(f"  FRAUD with contains_url_or_phone=0 : {c(lambda r: r['is_fraud']==1 and r['contains_url_or_phone']==0)}")
    print(f"  FRAUD with is_night_transaction=0  : {c(lambda r: r['is_fraud']==1 and r['is_night_transaction']==0)}")
    print(f"  FRAUD with urgency_score<=2        : {c(lambda r: r['is_fraud']==1 and r['urgency_score']<=2)}")

    print("\n--- SAMPLE ROWS (one per scenario) ---")
    print(",".join(COLUMNS))
    seen = {}
    for r in rows:
        s = r["fraud_scenario"]
        if s not in seen:
            seen[s] = r
    w = csv.writer(__import__("sys").stdout)
    for s in counts:
        if s in seen:
            r = seen[s]
            w.writerow([r["sms_text"], r["sender_header"], f'{r["amount"]:.2f}',
                        r["hour"], r["vpa"], r["app"], r["is_night_transaction"],
                        r["is_high_amount"], r["is_new_vpa"], r["contains_url_or_phone"],
                        r["urgency_score"], r["fraud_scenario"], r["is_fraud"]])


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic UPI/Banking SMS fraud dataset")
    ap.add_argument("-n", "--rows", type=int, default=2500, help="number of rows (default 2500)")
    ap.add_argument("-o", "--out", default="upi_sms_fraud_dataset.csv", help="output CSV path")
    ap.add_argument("--seed", type=int, default=42, help="random seed for reproducibility")
    args = ap.parse_args()

    random.seed(args.seed)
    out = args.out if os.path.isabs(args.out) else os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out)
    rows = generate(args.rows)
    write_csv(rows, out)
    report(rows)
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()
