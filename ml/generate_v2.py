"""
generate_v2.py - Graph- and time-aware synthetic UPI SMS fraud dataset.

Differences from v1 (generate_v1.py):
  * every row is a transaction with txn_id, full timestamp, user_id, device_id
    and receiver_vpa, so a temporal transaction graph can be built;
  * legitimate users have STABLE behaviour (regular payees, home device, usual hours);
  * fraud is generated as STRUCTURED PATTERNS (mule fan-in, bursts, shared-device
    rings, probe-then-drain, phishing followed by drain), not independent rows;
  * deliberate overlap: some fraud looks normal, some legit looks suspicious;
  * is_new_vpa is NOT stored - it must be computed later from per-user history.

Usage:  python ml/generate_v2.py -n 15000 --seed 42 -o data/raw/upi_v2.csv
"""
import argparse
import itertools
import random
import re
import string
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

START = datetime(2026, 4, 1)

BANKS = [("HDFC", "AD-HDFCBK"), ("SBI", "VK-SBIUPI"), ("ICICI", "AX-ICICIB"),
         ("AXIS", "JD-AXISBK"), ("PAYTM", "IM-PAYTM"), ("KOTAK", "VM-KOTAKB")]
APPS = ["GPay", "PhonePe", "Paytm", "BHIM", "AmazonPay", "Cred"]
MERCHANTS = [  # (vpa, typical_max_amount)
    ("swiggy@icici", 900), ("zomato@hdfcbank", 900), ("bigbasket@axis", 3000),
    ("irctc@sbi", 4000), ("uber@axis", 800), ("ola@icici", 700),
    ("amazonpay@apl", 5000), ("flipkart@axisbank", 6000), ("bookmyshow@ybl", 1500),
    ("jiomart@icici", 2500), ("dmart@hdfcbank", 3500), ("apollopharmacy@sbi", 1500),
    ("airtel@axis", 1200), ("jio@icici", 800), ("tatapower@axis", 2500),
    ("bescom@sbi", 2500), ("netflix@icici", 700), ("spotify@hdfcbank", 200),
    ("blinkit@ybl", 1200), ("myntra@axis", 4000), ("makemytrip@hdfcbank", 9000),
    ("starbucks@icici", 600), ("dominos@ybl", 800), ("pvrcinemas@axis", 1200),
    ("lenskart@hdfcbank", 4000),
]
FIRST = ["rahul", "priya", "amit", "sneha", "vikram", "anjali", "rohit", "deepa", "karan",
         "neha", "arjun", "pooja", "suresh", "kavita", "manish", "divya", "nikhil", "isha"]
HANDLES = ["okaxis", "oksbi", "okhdfcbank", "okicici", "ybl", "paytm"]
SCAM_WORDS = ["refunddesk", "winprize", "securedept", "kycupdate", "cashback.reward",
              "lottery2024", "quickrefund", "verify.now", "sbi.support", "helpdesk.upi"]
SCAM_HANDLES = ["upi", "okaxis", "ybl", "paytm"]


def rand_ref():
    return "".join(random.choices(string.digits, k=12))


def person_vpa():
    return f"{random.choice(FIRST)}{random.choice(['', '.', '_'])}{random.randint(1, 9999)}@{random.choice(HANDLES)}"


def scam_vpa():
    return f"{random.choice(SCAM_WORDS)}{random.randint(1, 99)}@{random.choice(SCAM_HANDLES)}"


def phone():
    return f"{random.choice('6789')}{''.join(random.choices(string.digits, k=9))}"


def bad_header():
    return random.choice([phone(), "".join(random.choices(string.ascii_uppercase, k=6)),
                          f"+91{phone()}"])


def fmt_date(ts):
    return ts.strftime("%d-%m-%y")


# ----------------------------------------------------------------------------
# Users and graph entities
# ----------------------------------------------------------------------------
def make_users(n_users):
    users = []
    p2p_pool = [person_vpa() for _ in range(n_users * 2)]
    merch_w = np.array([1 / (i + 1) for i in range(len(MERCHANTS))])  # skewed popularity
    merch_w /= merch_w.sum()
    for i in range(n_users):
        uid = f"U{i + 1:04d}"
        regular = [MERCHANTS[j][0] for j in np.random.choice(len(MERCHANTS), 4, replace=False, p=merch_w)]
        regular += random.sample(p2p_pool, random.randint(1, 3))          # family / friends
        peak = random.choice([(8, 12), (12, 17), (17, 23), (9, 20)])
        users.append(dict(
            user_id=uid, device=f"D{i + 1:04d}", device2=f"D{i + 1:04d}b" if random.random() < 0.1 else None,
            regular=regular, peak=peak, scale=np.random.lognormal(6.0, 0.6),
            bank=random.choice(BANKS), acc=f"{random.randint(0, 9999):04d}",
            app=random.choice(APPS), activity=np.random.lognormal(0, 0.5),
        ))
    # hard negative: ~4% of users share a device with a family member (legit shared device)
    for _ in range(max(1, n_users // 25)):
        a, b = random.sample(users, 2)
        b["device"] = a["device"]
    return users, p2p_pool, merch_w


def make_mules(k=160):
    """Mule accounts WITH A LIFECYCLE: each is active for only 8-20 days, then abandoned.
    ~35% have scam-looking names, the rest look like ordinary personal VPAs.
    New mules keep appearing over time, so a blacklist learned on old data goes stale."""
    mules = []
    for _ in range(k):
        start = random.randint(0, 85)
        mules.append(dict(vpa=scam_vpa() if random.random() < 0.35 else person_vpa(),
                          start=start, end=start + random.randint(8, 20)))
    return mules


def active_mule(mules, day):
    cand = [m for m in mules if m["start"] <= day <= m["end"]]
    return random.choice(cand or mules)["vpa"]


def day_of(ts):
    return (ts - START).days


# ----------------------------------------------------------------------------
# Row builders
# ----------------------------------------------------------------------------
def row(ts, user, vpa, amount, text, header, scenario, fraud, device=None, app=None):
    return dict(timestamp=ts, user_id=user["user_id"], receiver_vpa=vpa,
                device_id=device or user["device"], sender_header=header,
                sms_text=text, amount=round(float(amount), 2), app=app or user["app"],
                fraud_scenario=scenario, is_fraud=fraud)


def debit_text(user, ts, amount, vpa, style=None):
    bank = user["bank"][0]
    style = style or random.choice([0, 1, 2])
    if style == 0:
        return (f"Rs.{amount:.2f} debited from A/c XX{user['acc']} to VPA {vpa} on {fmt_date(ts)}. "
                f"UPI Ref No {rand_ref()}. If not you, call 1800-258-6161. -{bank}")
    if style == 1:
        return f"You have paid Rs.{amount:.2f} to {vpa} via {user['app']}. UPI Ref {rand_ref()}. -{bank}"
    return f"Sent Rs.{amount:.0f} from {bank} A/c XX{user['acc']} to {vpa}. Ref {rand_ref()}."


def rand_ts(day=None, hours=None, any_hour=False):
    day = random.randint(0, 89) if day is None else day
    if any_hour or hours is None:
        h = random.randint(0, 23)
    else:
        h = random.randint(hours[0], hours[1] - 1)
    return START + timedelta(days=day, hours=h, minutes=random.randint(0, 59), seconds=random.randint(0, 59))


# ----------------------------------------------------------------------------
# Legitimate behaviour
# ----------------------------------------------------------------------------
def gen_legit(n, users, p2p_pool, merch_w, mule_vpas):
    rows = []
    weights = np.array([u["activity"] for u in users])
    weights /= weights.sum()
    merch_max = dict(MERCHANTS)
    for _ in range(n):
        u = users[np.random.choice(len(users), p=weights)]
        r = random.random()
        late = random.random() < 0.08                       # legit late-night usage
        ts = rand_ts(hours=u["peak"], any_hour=late)
        device = u["device2"] if (u["device2"] and random.random() < 0.15) else None
        header = random.choice(BANKS)[1] if random.random() < 0.3 else u["bank"][1]

        if r < 0.70:                                        # regular payee
            vpa = random.choice(u["regular"])
            cap = merch_max.get(vpa, 3000)
            amt = min(max(np.random.lognormal(np.log(cap / 4), 0.7), 10), cap)
            scen = "Legit Regular Payment"
        elif r < 0.84:                                      # first time at a normal merchant
            j = np.random.choice(len(MERCHANTS), p=merch_w)
            vpa, cap = MERCHANTS[j]
            amt = min(max(np.random.lognormal(np.log(cap / 4), 0.7), 10), cap)
            scen = "Legit New Merchant"
        elif r < 0.92:                                      # new person-to-person
            vpa = random.choice(mule_vpas) if random.random() < 0.12 else random.choice(p2p_pool)
            amt = min(max(np.random.lognormal(np.log(u["scale"]), 0.8), 20), 30000)
            scen = "Legit New P2P"
        elif r < 0.97:                                      # large one-off (rent, hospital, appliance)
            vpa = random.choice(u["regular"] + random.sample(p2p_pool, 1))
            amt = random.uniform(30000, 120000)
            scen = "Legit High-Value Transfer"
        else:                                               # bill reminder with mild urgency
            biller = random.choice(["Tata Power", "BESCOM", "Airtel", "Jio"])
            amt = random.uniform(300, 3500)
            vpa = random.choice(["tatapower@axis", "bescom@sbi", "airtel@axis", "jio@icici"])
            tail = random.choice(["Pay via UPI to avoid late fee.", "Due in 2 days.",
                                  f"Queries: call {phone()}."])
            text = f"Reminder: Your {biller} bill of Rs{amt:,.2f} is due on {fmt_date(ts)}. {tail}"
            rows.append(row(ts, u, vpa, amt, text, header, "Legit Bill Reminder", 0, device))
            continue
        rows.append(row(ts, u, vpa, amt, debit_text(u, ts, amt, vpa), header, scen, 0, device))
    return rows


# ----------------------------------------------------------------------------
# Fraud patterns (each returns a list of rows that are related to each other)
# ----------------------------------------------------------------------------
def collect_text(amt, vpa):
    return random.choice([
        f"Congratulations! Cashback of Rs.{amt:.0f} awaits. Enter UPI PIN to receive. Request from {vpa}. Expires within 30 mins.",
        f"Payment request Rs.{amt:.0f} from {vpa}. Approve and enter UPI PIN to receive your refund.",
    ])


def pat_mule_fan_in(users, mules):
    day = random.randint(0, 89)
    mule = active_mule(mules, day)
    base = rand_ts(day, any_hour=True)
    rows = []
    for u in random.sample(users, random.randint(5, 12)):
        ts = base + timedelta(minutes=random.randint(0, 360))
        amt = random.uniform(1500, 40000)
        text = collect_text(amt, mule) if random.random() < 0.6 else debit_text(u, ts, amt, mule)
        header = bad_header() if random.random() < 0.6 else u["bank"][1]
        rows.append(row(ts, u, mule, amt, text, header, "Mule Fan-In", 1))
    return rows


def pat_burst(users, mules):
    u = random.choice(users)
    base = rand_ts(any_hour=True)
    vpas = list({active_mule(mules, day_of(base)) for _ in range(random.randint(1, 3))})
    rows = []
    for _ in range(random.randint(5, 8)):
        ts = base + timedelta(seconds=random.randint(0, 600))
        amt = random.uniform(100, 2500)
        vpa = random.choice(vpas)
        rows.append(row(ts, u, vpa, amt, debit_text(u, ts, amt, vpa), u["bank"][1], "Rapid Burst", 1))
    return rows


def pat_device_ring(users, mules):
    ring_device = f"F{random.randint(1, 999):04d}"
    base_day = next(RING_DAYS)          # rings are spread evenly over the 90 days
    rows = []
    for u in random.sample(users, random.randint(3, 5)):
        for _ in range(random.randint(2, 4)):
            ts = rand_ts(base_day + random.randint(0, 3), hours=(0, 6) if random.random() < 0.6 else (10, 20))
            amt = random.uniform(5000, 90000)
            vpa = active_mule(mules, day_of(ts))
            rows.append(row(ts, u, vpa, amt, debit_text(u, ts, amt, vpa), u["bank"][1],
                            "Shared-Device Ring", 1, device=ring_device))
    return rows


def pat_probe_drain(users, mules):
    u = random.choice(users)
    ts = rand_ts(any_hour=True)
    vpa = active_mule(mules, day_of(ts))
    probe = random.uniform(1, 10)
    rows = [row(ts, u, vpa, probe, debit_text(u, ts, probe, vpa), u["bank"][1], "Probe Then Drain", 1)]
    ts2 = ts + timedelta(minutes=random.randint(5, 40))
    big = random.uniform(20000, 95000)
    rows.append(row(ts2, u, vpa, big, debit_text(u, ts2, big, vpa), u["bank"][1], "Probe Then Drain", 1))
    return rows


def pat_phishing(users, mules):
    u = random.choice(users)
    ts = rand_ts(any_hour=True)
    link = random.choice([f"http://bit.ly/{''.join(random.choices(string.ascii_letters, k=6))}",
                          f"http://{random.randint(11, 200)}.{random.randint(1, 250)}.{random.randint(1, 250)}.{random.randint(1, 250)}/kyc",
                          f"http://kyc-update-{random.randint(1, 99)}.xyz/login", "http://secure-bank.apk"])
    text = random.choice([
        f"Dear customer, your KYC has expired. Account will be blocked immediately. Update now: {link}",
        f"Your {u['bank'][0]} account is suspended. Verify within 24 hours: {link} or call {phone()}",
        f"Urgent: PAN not linked, account blocked immediately. Call {phone()} now.",
        f"Your electricity will be disconnected tonight. Pay pending bill: {link}",
    ])
    rows = [row(ts, u, None, 0, text, bad_header(), "Phishing", 1)]
    if random.random() < 0.35:                               # victim falls for it -> drain
        ts2 = ts + timedelta(minutes=random.randint(10, 300))
        amt, vpa = random.uniform(5000, 80000), active_mule(mules, day_of(ts2))
        rows.append(row(ts2, u, vpa, amt, debit_text(u, ts2, amt, vpa), u["bank"][1], "Phishing", 1))
    return rows


def pat_stealth(users, mules):
    """Looks completely normal: daytime, ordinary amount, bank header, personal-looking VPA."""
    u = random.choice(users)
    ts = rand_ts(hours=(10, 19))
    amt = random.uniform(500, 15000)
    vpa = active_mule(mules, day_of(ts))
    return [row(ts, u, vpa, amt, debit_text(u, ts, amt, vpa), u["bank"][1], "Stealth Fraud", 1)]


PATTERNS = [(pat_mule_fan_in, 0.28), (pat_burst, 0.14), (pat_device_ring, 0.14),
            (pat_probe_drain, 0.10), (pat_phishing, 0.20), (pat_stealth, 0.14)]


RING_DAYS = itertools.cycle([0])


def gen_fraud(n_fraud, users, mules):
    global RING_DAYS
    days = list(range(0, 87, 4))
    random.shuffle(days)
    RING_DAYS = itertools.cycle(days)
    rows = []
    for fn, share in PATTERNS:
        target, got = int(n_fraud * share), 0
        while got < target:
            chunk = fn(users, mules)
            rows += chunk
            got += len(chunk)
    return rows


# ----------------------------------------------------------------------------
# Text-derived flags (computed from the SMS, never hand-set)
# ----------------------------------------------------------------------------
URL_RE = re.compile(r"(https?://|bit\.ly|tinyurl|\.apk|\.xyz|\b\d{1,3}(\.\d{1,3}){3}\b)", re.I)
PHONE_RE = re.compile(r"(?<![\d.])(\+91)?[6-9]\d{9}(?!\d)")
URGENCY = [(5, ["blocked immediately", "disconnected tonight"]),
           (4, ["expired", "within 24 hours", "suspended"]),
           (3, ["within 30 mins", "urgent", "expires"]),
           (2, ["avoid late fee", "due in", "is due on"])]


def urgency(text):
    t = text.lower()
    for score, kws in URGENCY:
        if any(k in t for k in kws):
            return score
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=15000, help="approx total rows")
    ap.add_argument("--users", type=int, default=400)
    ap.add_argument("--fraud-rate", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("-o", default="data/raw/upi_v2.csv")
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)

    users, p2p_pool, merch_w = make_users(a.users)
    mules = make_mules()
    fraud = gen_fraud(int(a.n * a.fraud_rate), users, mules)
    legit = gen_legit(a.n - len(fraud), users, p2p_pool, merch_w, [m['vpa'] for m in mules])

    df = pd.DataFrame(legit + fraud).sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "txn_id", [f"T{i + 1:06d}" for i in range(len(df))])
    df["contains_url_or_phone"] = df["sms_text"].apply(
        lambda s: int(bool(URL_RE.search(s) or PHONE_RE.search(s))))
    df["urgency_score"] = df["sms_text"].apply(urgency)
    df.to_csv(a.o, index=False)

    print(f"Saved {len(df)} rows -> {a.o}")
    print(f"Fraud rate: {df.is_fraud.mean():.2%} | users: {df.user_id.nunique()} | "
          f"VPAs: {df.receiver_vpa.nunique()} | devices: {df.device_id.nunique()}")
    print(df.groupby("fraud_scenario").is_fraud.agg(["count", "mean"]))


if __name__ == "__main__":
    main()
