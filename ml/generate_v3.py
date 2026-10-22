"""
generate_v3.py - harder, guide-compliant synthetic UPI SMS fraud dataset (Phase 1 spec).

Changes from v2 (generate_v2.py):
  * scale: ~1,000 users, 180 days, 25k-35k rows, base fraud rate ~5.5% (5-8% after label noise);
  * the "scam word in payee name" shortcut is removed: only ~5% of mule accounts get
    scam-looking names, and some LEGIT payees have refund / support / kyc-like names
    (flipkart.refund@axisbank refunds, jiofiber.support@icici bills, ...);
  * mule networks (C8): 10-20 rings of 3-6 accounts. Victims pay a collector account, which
    FORWARDS the money to other ring accounts within minutes (the forwards are rows too);
  * new fraud types: C2 fake payment proof, C5 QR swap, C7 investment / job scam;
  * new columns: user_vpa, txn_type, channel, fraud_type, scenario_id;
  * ~2% label noise (flipped is_fraud), recorded in a separate file, never as a column;
  * more hard negatives: legit credits and refunds, legit collect requests, bank short-code
    senders, family fan-out, late-night food orders, small shops with personal VPAs.

Every v2 column keeps its name and meaning, so the v2 feature scripts run unchanged.
fraud_scenario, fraud_type, scenario_id and the noise file are NEVER model features.

Usage:  python ml/generate_v3.py -n 30000 --users 1000 --days 180 --seed 42 -o data/raw/upi_v3.csv
"""
import argparse
import itertools
import os
import random
import re
import string
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

START = datetime(2026, 4, 1)
DAYS = 180                       # set from --days in main()

BANKS = [("HDFC", "AD-HDFCBK"), ("SBI", "VK-SBIUPI"), ("ICICI", "AX-ICICIB"),
         ("AXIS", "JD-AXISBK"), ("PAYTM", "IM-PAYTM"), ("KOTAK", "VM-KOTAKB")]
SHORT_CODES = ["56161", "567676", "57575", "5676791", "9223"]      # real banks also send from short codes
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
    # legit payees whose names look like scam handles (so the word alone is not proof)
    ("jiofiber.support@icici", 1500), ("cred.rewards@axis", 2000), ("lic.helpdesk@sbi", 6000),
    ("nsdl.kyc@sbi", 200), ("paytm.cashback@paytm", 500), ("secure.insurance@hdfcbank", 3000),
]
REFUNDERS = ["flipkart.refund@axisbank", "amazon.refunds@apl", "irctc.refund@sbi",
             "myntra.refund@axis", "paytm.cashback@paytm", "swiggy.refund@icici"]
FOOD = ["swiggy@icici", "zomato@hdfcbank", "dominos@ybl", "blinkit@ybl"]
COLLECTORS = ["irctc@sbi", "amazonpay@apl", "jio@icici", "airtel@axis", "makemytrip@hdfcbank"]
EMPLOYERS = ["acmecorp.payroll@hdfcbank", "infotech.salary@icici", "citymetro.pay@sbi", "brightedu@axis"]
FIRST = ["rahul", "priya", "amit", "sneha", "vikram", "anjali", "rohit", "deepa", "karan",
         "neha", "arjun", "pooja", "suresh", "kavita", "manish", "divya", "nikhil", "isha",
         "ramesh", "sunita", "ajay", "meena", "ravi", "lakshmi", "farhan", "zoya", "gurpreet", "joseph"]
SURNAMES = ["sharma", "gupta", "patel", "reddy", "iyer", "khan", "singh", "das", "nair", "jain"]
SHOP_KINDS = ["kirana", "store", "medicals", "tea", "mobiles", "stationery", "bakery", "fruits"]
HANDLES = ["okaxis", "oksbi", "okhdfcbank", "okicici", "ybl", "paytm"]
SCAM_WORDS = ["refunddesk", "winprize", "securedept", "kycupdate", "cashback.reward",
              "lottery2024", "quickrefund", "verify.now", "sbi.support", "helpdesk.upi"]
SCAM_HANDLES = ["upi", "okaxis", "ybl", "paytm"]

USED_VPAS = set()


def rand_ref():
    return "".join(random.choices(string.digits, k=12))


def _unique(make):
    while True:
        v = make()
        if v not in USED_VPAS:
            USED_VPAS.add(v)
            return v


def person_vpa():
    return _unique(lambda: f"{random.choice(FIRST)}{random.choice(['', '.', '_'])}"
                           f"{random.randint(1, 9999)}@{random.choice(HANDLES)}")


def scam_vpa():
    return _unique(lambda: f"{random.choice(SCAM_WORDS)}{random.randint(1, 99)}@{random.choice(SCAM_HANDLES)}")


def phone():
    return f"{random.choice('6789')}{''.join(random.choices(string.digits, k=9))}"


def bad_header():
    return random.choice([phone(), "".join(random.choices(string.ascii_uppercase, k=6)),
                          f"+91{phone()}"])


def fmt_date(ts):
    return ts.strftime("%d-%m-%y")


def display_name(vpa):
    """Name shown in a QR payment SMS for a merchant or shop."""
    return SHOP_NAMES.get(vpa) or vpa.split("@")[0].split(".")[0].upper()


SHOP_NAMES = {}                   # shop vpa -> display name (shop owners use personal VPAs)


# ----------------------------------------------------------------------------
# Users and graph entities
# ----------------------------------------------------------------------------
def make_users(n_users):
    users = []
    own = [person_vpa() for _ in range(n_users)]                      # each user's own VPA
    external = [person_vpa() for _ in range(n_users)]                 # people outside the dataset
    shops = []
    for _ in range(max(20, n_users // 10)):
        s, k = random.choice(SURNAMES), random.choice(SHOP_KINDS)
        vpa = _unique(lambda: random.choice([f"{s}{k}{random.randint(1, 99)}@{random.choice(HANDLES)}",
                                             f"{random.choice(FIRST)}{random.randint(1, 9999)}@{random.choice(HANDLES)}"]))
        SHOP_NAMES[vpa] = f"{s.upper()} {k.upper()}"
        shops.append((vpa, random.choice([300, 600, 1200, 2500])))
    merch_w = np.array([1 / (i + 1) for i in range(len(MERCHANTS))])  # skewed popularity
    merch_w /= merch_w.sum()
    for i in range(n_users):
        uid = f"U{i + 1:04d}"
        regular = [MERCHANTS[j][0] for j in np.random.choice(len(MERCHANTS), 4, replace=False, p=merch_w)]
        regular += [s[0] for s in random.sample(shops, random.randint(1, 2))]
        friends = [own[j] for j in random.sample(range(n_users), 3) if j != i]
        family = random.sample(friends + random.sample(external, 2), random.randint(1, 3))
        users.append(dict(
            user_id=uid, vpa=own[i], device=f"D{i + 1:04d}",
            device2=f"D{i + 1:04d}b" if random.random() < 0.1 else None,
            regular=regular + family, family=family, peak=random.choice([(8, 12), (12, 17), (17, 23), (9, 20)]),
            scale=np.random.lognormal(6.0, 0.6), bank=random.choice(BANKS), acc=f"{random.randint(0, 9999):04d}",
            app=random.choice(APPS), activity=np.random.lognormal(0, 0.5),
            employer=random.choice(EMPLOYERS) if random.random() < 0.35 else None,
        ))
    # hard negative: ~4% of users share a device with a family member (legit shared device)
    for _ in range(max(1, n_users // 25)):
        a, b = random.sample(users, 2)
        b["device"] = a["device"]
    p2p_pool = external + own                 # P2P payees: half are other users (who also send money)
    return users, p2p_pool, merch_w, shops


def make_mules(k):
    """Mule accounts WITH A LIFECYCLE: each is active for only 8-20 days, then abandoned.
    Only ~5% have scam-looking names; the rest look like ordinary personal VPAs."""
    mules = []
    for _ in range(k):
        start = random.randint(0, DAYS - 5)
        mules.append(dict(vpa=scam_vpa() if random.random() < 0.05 else person_vpa(),
                          start=start, end=start + random.randint(8, 20)))
    return mules


def make_rings(n_rings, first_uid):
    """Mule networks (C8): 3-6 accounts, active 8-20 days. Each account is a real bank account
    (user_id + own VPA + device). 1-2 collectors receive victim money and forward it on."""
    rings, uid = [], first_uid
    for r in range(n_rings):
        start = int(r * (DAYS - 20) / n_rings) + random.randint(0, 6)
        size = random.randint(3, 6)
        devices = [f"M{r + 1:02d}{c}" for c in "ab"][:1 + (size >= 5)]  # ring operators share 1-2 phones
        accts = []
        for _ in range(size):
            accts.append(dict(user_id=f"U{uid:04d}", vpa=scam_vpa() if random.random() < 0.05 else person_vpa(),
                              device=random.choice(devices), bank=random.choice(BANKS),
                              acc=f"{random.randint(0, 9999):04d}", app=random.choice(APPS)))
            uid += 1
        n_col = 1 if size <= 4 else 2
        rings.append(dict(id=f"RING{r + 1:02d}", start=start, end=start + random.randint(8, 20),
                          collectors=accts[:n_col], layer=accts[n_col:]))
    return rings


def active_mule(mules, day):
    cand = [m for m in mules if m["start"] <= day <= m["end"]]
    return random.choice(cand or mules)["vpa"]


def day_of(ts):
    return (ts - START).days


# ----------------------------------------------------------------------------
# Row builders
# ----------------------------------------------------------------------------
SCEN_IDS = itertools.count(1)


def new_scenario_id():
    return f"S{next(SCEN_IDS):05d}"


def row(ts, user, vpa, amount, text, header, scenario, fraud, device=None, app=None,
        txn_type="debit", channel="manual", ftype="none", sid="none"):
    return dict(timestamp=ts, user_id=user["user_id"], receiver_vpa=vpa,
                device_id=device or user["device"], sender_header=header,
                sms_text=text, amount=round(float(amount), 2), app=app or user["app"],
                fraud_scenario=scenario, is_fraud=fraud, user_vpa=user["vpa"],
                txn_type=txn_type, channel=channel, fraud_type=ftype, scenario_id=sid)


def debit_text(user, ts, amount, vpa, style=None):
    bank = user["bank"][0]
    style = style or random.choice([0, 1, 2])
    if style == 0:
        return (f"Rs.{amount:.2f} debited from A/c XX{user['acc']} to VPA {vpa} on {fmt_date(ts)}. "
                f"UPI Ref No {rand_ref()}. If not you, call 1800-258-6161. -{bank}")
    if style == 1:
        return f"You have paid Rs.{amount:.2f} to {vpa} via {user['app']}. UPI Ref {rand_ref()}. -{bank}"
    return f"Sent Rs.{amount:.0f} from {bank} A/c XX{user['acc']} to {vpa}. Ref {rand_ref()}."


def qr_text(user, amount, name, vpa):
    return (f"Paid Rs.{amount:.2f} to {name} (VPA {vpa}) by scanning QR via {user['app']}. "
            f"UPI Ref {rand_ref()}. -{user['bank'][0]}")


def credit_text(user, ts, amount, vpa, note=""):
    bank = user["bank"][0]
    return random.choice([
        f"Rs.{amount:.2f} credited to A/c XX{user['acc']} from VPA {vpa} on {fmt_date(ts)}. UPI Ref No {rand_ref()}.{note} -{bank}",
        f"Received Rs.{amount:.2f} from {vpa} in your {bank} A/c XX{user['acc']}. Ref {rand_ref()}.{note}",
    ])


def rand_ts(day=None, hours=None, any_hour=False):
    day = random.randint(0, DAYS - 1) if day is None else min(day, DAYS - 1)
    if any_hour or hours is None:
        h = random.randint(0, 23)
    else:
        h = random.randint(hours[0], hours[1] - 1)
    return START + timedelta(days=day, hours=h, minutes=random.randint(0, 59), seconds=random.randint(0, 59))


def bank_header(u):
    if random.random() < 0.03:                               # legit SMS from a bank short code
        return random.choice(SHORT_CODES)
    return random.choice(BANKS)[1] if random.random() < 0.3 else u["bank"][1]


# ----------------------------------------------------------------------------
# Legitimate behaviour
# ----------------------------------------------------------------------------
def gen_legit(n, users, p2p_pool, merch_w, shops, mule_vpas):
    rows = []
    weights = np.array([u["activity"] for u in users])
    weights /= weights.sum()
    merch_max = dict(MERCHANTS + shops)
    while len(rows) < n:
        u = users[np.random.choice(len(users), p=weights)]
        r = random.random()
        late = random.random() < 0.08                       # legit late-night usage
        ts = rand_ts(hours=u["peak"], any_hour=late)
        device = u["device2"] if (u["device2"] and random.random() < 0.15) else None
        header = bank_header(u)

        def add(vpa, amt, scen, text=None, txn_type="debit", channel="manual", t=ts):
            rows.append(row(t, u, vpa, amt, text or debit_text(u, t, amt, vpa), header, scen, 0,
                            device, txn_type=txn_type, channel=channel))

        if r < 0.62:                                        # regular payee (merchant, shop, family)
            vpa = random.choice(u["regular"])
            cap = merch_max.get(vpa, 3000)
            amt = min(max(np.random.lognormal(np.log(cap / 4), 0.7), 10), cap)
            if vpa in merch_max and random.random() < 0.45:
                add(vpa, amt, "Legit Regular Payment", qr_text(u, amt, display_name(vpa), vpa), channel="qr")
            else:
                add(vpa, amt, "Legit Regular Payment", channel="link" if random.random() < 0.15 else "manual")
        elif r < 0.73:                                      # first time at a normal merchant or a new shop
            if random.random() < 0.6:
                vpa, cap = MERCHANTS[np.random.choice(len(MERCHANTS), p=merch_w)]
            else:
                vpa, cap = random.choice(shops)
            amt = min(max(np.random.lognormal(np.log(cap / 4), 0.7), 10), cap)
            qr = random.random() < 0.5
            add(vpa, amt, "Legit New Merchant", qr_text(u, amt, display_name(vpa), vpa) if qr else None,
                channel="qr" if qr else "manual")
        elif r < 0.80:                                      # new person-to-person
            vpa = random.choice(mule_vpas) if random.random() < 0.12 else random.choice(p2p_pool)
            amt = min(max(np.random.lognormal(np.log(u["scale"]), 0.8), 20), 30000)
            add(vpa, amt, "Legit New P2P", channel="qr" if random.random() < 0.2 else "manual")
        elif r < 0.835:                                     # large one-off (rent, hospital, appliance)
            vpa = random.choice(u["regular"] + random.sample(p2p_pool, 1))
            add(vpa, random.uniform(30000, 120000), "Legit High-Value Transfer")
        elif r < 0.865:                                     # bill reminder with mild urgency
            biller = random.choice(["Tata Power", "BESCOM", "Airtel", "Jio"])
            amt = random.uniform(300, 3500)
            vpa = random.choice(["tatapower@axis", "bescom@sbi", "airtel@axis", "jio@icici"])
            tail = random.choice(["Pay via UPI to avoid late fee.", "Due in 2 days.",
                                  f"Queries: call {phone()}."])
            text = f"Reminder: Your {biller} bill of Rs{amt:,.2f} is due on {fmt_date(ts)}. {tail}"
            add(vpa, amt, "Legit Bill Reminder", text, txn_type="alert")
        elif r < 0.93:                                      # money received (friend, salary, refund)
            k = random.random()
            if k < 0.45:
                vpa, amt, scen, note = random.choice(u["family"] + random.sample(p2p_pool, 2)), \
                    min(max(np.random.lognormal(np.log(u["scale"]), 0.8), 20), 30000), "Legit Credit", ""
            elif k < 0.85:
                vpa, amt, scen = random.choice(REFUNDERS), random.uniform(99, 6000), "Legit Refund Credit"
                note = random.choice([" Refund for your order.", " Cashback credited.", ""])
            else:
                vpa = u["employer"] or random.choice(EMPLOYERS)
                amt, scen, note = random.uniform(15000, 90000), "Legit Salary Credit", " Salary."
            add(vpa, amt, scen, credit_text(u, ts, amt, vpa, note), txn_type="credit")
        elif r < 0.95:                                      # genuine collect request from a big merchant
            vpa, amt = random.choice(COLLECTORS), random.uniform(150, 6000)
            text = random.choice([
                f"Payment request Rs.{amt:.0f} from {vpa}. Approve in your UPI app to complete your booking.",
                f"{display_name(vpa)} has sent a collect request of Rs.{amt:.2f}. Approve to pay. Ignore if not initiated by you.",
            ])
            add(vpa, amt, "Legit Collect Request", text, txn_type="collect", channel="collect")
        elif r < 0.962:                                     # family fan-out: several family members in minutes
            for fam in random.sample(u["family"] + random.sample(p2p_pool, 3), random.randint(3, 4)):
                t2 = ts + timedelta(minutes=random.randint(0, 25))
                amt = random.uniform(500, 8000)
                add(fam, amt, "Legit Family Fan-Out", debit_text(u, t2, amt, fam), t=t2)
        else:                                               # late-night food order
            t2 = rand_ts(day_of(ts), hours=(23, 24)) if random.random() < 0.5 else rand_ts(day_of(ts), hours=(0, 3))
            vpa = random.choice(FOOD)
            amt = random.uniform(150, 1400)
            add(vpa, amt, "Legit Late-Night Food", t=t2, text=debit_text(u, t2, amt, vpa))
    return rows[:n]


# ----------------------------------------------------------------------------
# Fraud patterns (each returns a list of rows that are related to each other)
# ----------------------------------------------------------------------------
def collect_text(amt, vpa):
    return random.choice([
        f"Congratulations! Cashback of Rs.{amt:.0f} awaits. Enter UPI PIN to receive. Request from {vpa}. Expires within 30 mins.",
        f"Payment request Rs.{amt:.0f} from {vpa}. Approve and enter UPI PIN to receive your refund.",
    ])


def victim_payment(u, ts, vpa, amt, scen, sid):
    """One victim paying a mule: either a collect-request scam (C1) or a direct debit (C8)."""
    if random.random() < 0.5:
        header = bad_header() if random.random() < 0.4 else u["bank"][1]
        return row(ts, u, vpa, amt, collect_text(amt, vpa), header, scen, 1,
                   txn_type="collect", channel="collect", ftype="C1", sid=sid)
    return row(ts, u, vpa, amt, debit_text(u, ts, amt, vpa), u["bank"][1], scen, 1,
               channel=random.choice(["manual", "qr", "link"]), ftype="C8", sid=sid)


def pat_mule_fan_in(users, mules, ctx):
    day = random.randint(0, DAYS - 1)
    mule = active_mule(mules, day)
    base = rand_ts(day, any_hour=True)
    sid = new_scenario_id()
    rows = []
    for u in random.sample(users, random.randint(4, 10)):
        ts = base + timedelta(minutes=random.randint(0, 360))
        rows.append(victim_payment(u, ts, mule, random.uniform(1500, 40000), "Mule Fan-In", sid))
    return rows


def forward(acct, ts, amt, to, ring_id):
    return row(ts, acct, to["vpa"], amt, debit_text(acct, ts, amt, to["vpa"]), acct["bank"][1],
               "Mule Forwarding", 1, device=acct["device"], ftype="C8", sid=ring_id)


def pat_mule_ring(users, mules, ctx):
    """Victims pay a ring collector; the collector forwards most of it to 1-2 layer accounts
    within minutes, and a layer account sometimes forwards again (multi-hop chain)."""
    ring = next(ctx["rings"])
    day = random.randint(ring["start"], ring["end"])
    base = rand_ts(day, any_hour=True)
    col = random.choice(ring["collectors"])
    rows = []
    for u in random.sample(users, random.randint(1, 4)):
        ts = base + timedelta(minutes=random.randint(0, 180))
        amt = random.uniform(2000, 40000)
        rows.append(victim_payment(u, ts, col["vpa"], amt, "Mule Ring", ring["id"]))
        t1 = ts + timedelta(minutes=random.randint(2, 25))
        left = amt * random.uniform(0.85, 0.98)
        targets = random.sample(ring["layer"], min(len(ring["layer"]), random.randint(1, 2)))
        shares = np.random.dirichlet(np.ones(len(targets)) * 3)
        for to, share in zip(targets, shares):
            part = left * share
            rows.append(forward(col, t1, part, to, ring["id"]))
            others = [a for a in ring["layer"] if a is not to]
            if others and random.random() < 0.35:                   # second hop
                t2 = t1 + timedelta(minutes=random.randint(3, 60))
                rows.append(forward(to, t2, part * random.uniform(0.8, 0.97), random.choice(others), ring["id"]))
            t1 += timedelta(minutes=random.randint(1, 8))
    return rows


def pat_burst(users, mules, ctx):
    u = random.choice(users)
    base = rand_ts(any_hour=True)
    vpas = list({active_mule(mules, day_of(base)) for _ in range(random.randint(1, 3))})
    sid, rows = new_scenario_id(), []
    for _ in range(random.randint(4, 7)):
        ts = base + timedelta(seconds=random.randint(0, 600))
        amt = random.uniform(100, 2500)
        vpa = random.choice(vpas)
        rows.append(row(ts, u, vpa, amt, debit_text(u, ts, amt, vpa), u["bank"][1], "Rapid Burst", 1,
                        ftype="C6", sid=sid))
    return rows


def pat_device_ring(users, mules, ctx):
    ring_device = f"F{random.randint(1, 9999):04d}"
    base_day = next(ctx["ring_days"])          # rings are spread evenly over the period
    sid, rows = new_scenario_id(), []
    for u in random.sample(users, random.randint(3, 5)):
        for _ in range(random.randint(2, 3)):
            ts = rand_ts(base_day + random.randint(0, 3), hours=(0, 6) if random.random() < 0.6 else (10, 20))
            amt = random.uniform(5000, 90000)
            vpa = active_mule(mules, day_of(ts))
            rows.append(row(ts, u, vpa, amt, debit_text(u, ts, amt, vpa), u["bank"][1],
                            "Shared-Device Ring", 1, device=ring_device, ftype="C6", sid=sid))
    return rows


def pat_probe_drain(users, mules, ctx):
    u = random.choice(users)
    ts = rand_ts(any_hour=True)
    vpa = active_mule(mules, day_of(ts))
    sid = new_scenario_id()
    probe = random.uniform(1, 10)
    rows = [row(ts, u, vpa, probe, debit_text(u, ts, probe, vpa), u["bank"][1], "Probe Then Drain", 1,
                ftype="C9", sid=sid)]
    ts2 = ts + timedelta(minutes=random.randint(5, 40))
    big = random.uniform(20000, 95000)
    rows.append(row(ts2, u, vpa, big, debit_text(u, ts2, big, vpa), u["bank"][1], "Probe Then Drain", 1,
                    ftype="C9", sid=sid))
    return rows


def pat_phishing(users, mules, ctx):
    u = random.choice(users)
    ts = rand_ts(any_hour=True)
    sid = new_scenario_id()
    link = random.choice([f"http://bit.ly/{''.join(random.choices(string.ascii_letters, k=6))}",
                          f"http://{random.randint(11, 200)}.{random.randint(1, 250)}.{random.randint(1, 250)}.{random.randint(1, 250)}/kyc",
                          f"http://kyc-update-{random.randint(1, 99)}.xyz/login", "http://secure-bank.apk"])
    text = random.choice([
        f"Dear customer, your KYC has expired. Account will be blocked immediately. Update now: {link}",
        f"Your {u['bank'][0]} account is suspended. Verify within 24 hours: {link} or call {phone()}",
        f"Urgent: PAN not linked, account blocked immediately. Call {phone()} now.",
        f"Your electricity will be disconnected tonight. Pay pending bill: {link}",
    ])
    rows = [row(ts, u, None, 0, text, bad_header(), "Phishing", 1, txn_type="alert",
                channel="link" if "http" in text else "manual", ftype="C3", sid=sid)]
    if random.random() < 0.35:                               # victim falls for it -> drain
        ts2 = ts + timedelta(minutes=random.randint(10, 300))
        amt, vpa = random.uniform(5000, 80000), active_mule(mules, day_of(ts2))
        rows.append(row(ts2, u, vpa, amt, debit_text(u, ts2, amt, vpa), u["bank"][1], "Phishing", 1,
                        ftype="C3", sid=sid))
    return rows


def pat_stealth(users, mules, ctx):
    """Looks completely normal: daytime, ordinary amount, bank header, personal-looking VPA."""
    u = random.choice(users)
    ts = rand_ts(hours=(10, 19))
    amt = random.uniform(500, 15000)
    vpa = active_mule(mules, day_of(ts))
    return [row(ts, u, vpa, amt, debit_text(u, ts, amt, vpa), u["bank"][1], "Stealth Fraud", 1,
                ftype="C4", sid=new_scenario_id())]


def pat_fake_proof(users, mules, ctx):
    """C2: a seller gets a fake 'credited' SMS from a 10-digit number (no money arrived), then is
    asked to send back the 'extra' amount - that refund is the real loss."""
    u = random.choice(users)
    ts = rand_ts(hours=(9, 22))
    vpa = active_mule(mules, day_of(ts))
    sid = new_scenario_id()
    claimed = random.choice([5000, 8000, 10000, 15000, 20000, 25000]) + random.choice([0, 0, 500])
    rows = [row(ts, u, vpa, claimed, credit_text(u, ts, claimed, vpa), random.choice([phone(), f"+91{phone()}"]),
                "Fake Payment Proof", 1, txn_type="credit", ftype="C2", sid=sid)]
    if random.random() < 0.6:                                # victim "returns the extra"
        ts2 = ts + timedelta(minutes=random.randint(3, 40))
        back = claimed * random.uniform(0.3, 0.9)
        rows.append(row(ts2, u, vpa, back, debit_text(u, ts2, back, vpa), u["bank"][1], "Fake Payment Proof", 1,
                        channel=random.choice(["manual", "qr"]), ftype="C2", sid=sid))
    return rows


def pat_qr_swap(users, mules, ctx):
    """C5: a fraudster pastes their own QR over a shop's QR. Several of the shop's regular
    customers pay a personal VPA while the SMS still shows the shop's name."""
    shop_vpa, cap = random.choice(ctx["shops"])
    regulars = [u for u in users if shop_vpa in u["regular"]] or users
    day = random.randint(0, DAYS - 7)
    fake = active_mule(mules, day)
    sid, rows = new_scenario_id(), []
    for u in random.sample(regulars, min(len(regulars), random.randint(2, 5))):
        ts = rand_ts(day + random.randint(0, 5), hours=u["peak"])
        amt = min(max(np.random.lognormal(np.log(cap / 4), 0.7), 10), cap)
        rows.append(row(ts, u, fake, amt, qr_text(u, amt, SHOP_NAMES[shop_vpa], fake), u["bank"][1],
                        "QR Swap", 1, channel="qr", ftype="C5", sid=sid))
    return rows


def pat_investment(users, mules, ctx):
    """C7: 'task' or investment scam. Small real credits first build trust, then the victim pays
    the same new payee again and again with GROWING amounts over several days."""
    u = random.choice(users)
    day = random.randint(0, DAYS - 16)
    vpa = active_mule(mules, day)
    sid, rows = new_scenario_id(), []
    ts = rand_ts(day, hours=(10, 22))
    if random.random() < 0.5:                                # the lure
        text = random.choice([
            f"Earn Rs 3000-8000 daily from home. Like videos and get paid. WhatsApp {phone()}",
            f"Part-time job offer: rate hotels online, daily payout. Join: http://t.me/earn{random.randint(10, 999)}",
            f"Guaranteed 30% monthly returns on crypto. Limited slots. Call {phone()}",
        ])
        rows.append(row(ts, u, None, 0, text, bad_header(), "Investment Scam", 1, txn_type="alert",
                        channel="link" if "http" in text else "manual", ftype="C7", sid=sid))
    for _ in range(random.randint(1, 2)):                    # small payouts back
        ts += timedelta(hours=random.randint(2, 30))
        amt = random.uniform(100, 600)
        rows.append(row(ts, u, vpa, amt, credit_text(u, ts, amt, vpa), u["bank"][1], "Investment Scam", 1,
                        txn_type="credit", ftype="C7", sid=sid))
    amt = random.uniform(800, 3000)
    for _ in range(random.randint(3, 5)):                    # growing deposits
        ts += timedelta(hours=random.randint(8, 72))
        rows.append(row(ts, u, vpa, amt, debit_text(u, ts, amt, vpa), u["bank"][1], "Investment Scam", 1,
                        channel=random.choice(["link", "manual"]), ftype="C7", sid=sid))
        amt *= random.uniform(1.6, 2.8)
    return rows


PATTERNS = [(pat_mule_fan_in, 0.17), (pat_mule_ring, 0.19), (pat_burst, 0.10), (pat_device_ring, 0.09),
            (pat_probe_drain, 0.07), (pat_phishing, 0.12), (pat_stealth, 0.08), (pat_fake_proof, 0.06),
            (pat_qr_swap, 0.06), (pat_investment, 0.06)]


def gen_fraud(n_fraud, users, mules, rings, shops):
    days = list(range(0, DAYS - 3, 4))
    random.shuffle(days)
    ctx = dict(ring_days=itertools.cycle(days), rings=itertools.cycle(rings), shops=shops)
    rows = []
    for fn, share in PATTERNS:
        target, got = int(n_fraud * share), 0
        while got < target:
            chunk = fn(users, mules, ctx)
            rows += chunk
            got += len(chunk)
    return rows


# ----------------------------------------------------------------------------
# Text-derived flags (computed from the SMS, never hand-set) - identical to v2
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


COLUMNS = ["txn_id", "timestamp", "user_id", "receiver_vpa", "device_id", "sender_header", "sms_text",
           "amount", "app", "fraud_scenario", "is_fraud", "contains_url_or_phone", "urgency_score",
           "user_vpa", "txn_type", "channel", "fraud_type", "scenario_id"]


def main():
    global DAYS
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=30000, help="approx total rows")
    ap.add_argument("--users", type=int, default=1000)
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--fraud-rate", type=float, default=0.055, help="before label noise")
    ap.add_argument("--noise", type=float, default=0.02, help="share of rows whose label is flipped")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("-o", default="data/raw/upi_v3.csv")
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    DAYS = a.days

    users, p2p_pool, merch_w, shops = make_users(a.users)
    mules = make_mules(int(160 * a.days / 90))
    rings = make_rings(random.randint(10, 20), a.users + 1)
    fraud = gen_fraud(int(a.n * a.fraud_rate), users, mules, rings, shops)
    legit = gen_legit(a.n - len(fraud), users, p2p_pool, merch_w, shops, [m["vpa"] for m in mules])

    df = pd.DataFrame(legit + fraud)
    df = df[df.timestamp < START + timedelta(days=a.days)]   # forwards near the end can spill over
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df.insert(0, "txn_id", [f"T{i + 1:06d}" for i in range(len(df))])
    df["contains_url_or_phone"] = df["sms_text"].apply(
        lambda s: int(bool(URL_RE.search(s) or PHONE_RE.search(s))))
    df["urgency_score"] = df["sms_text"].apply(urgency)

    # label noise: flip is_fraud on a random share of rows; the ids go to a separate file only
    rng = np.random.default_rng(a.seed)
    flip = rng.choice(len(df), size=int(round(a.noise * len(df))), replace=False)
    noise = pd.DataFrame({"txn_id": df.txn_id.values[flip], "true_is_fraud": df.is_fraud.values[flip]})
    df.loc[flip, "is_fraud"] = 1 - df.loc[flip, "is_fraud"]

    df[COLUMNS].to_csv(a.o, index=False)
    noise_path = os.path.splitext(a.o)[0] + "_noise_ids.csv"
    noise.sort_values("txn_id").to_csv(noise_path, index=False)

    print(f"Saved {len(df)} rows -> {a.o} | {len(noise)} flipped labels -> {noise_path}")
    print(f"Fraud rate: {df.is_fraud.mean():.2%} (before noise {1 - (df.fraud_type == 'none').mean():.2%}) | "
          f"users: {df.user_id.nunique()} | VPAs: {df.receiver_vpa.nunique()} | devices: {df.device_id.nunique()} | "
          f"rings: {len(rings)}")
    print(df.groupby(["fraud_type", "fraud_scenario"]).is_fraud.agg(["count", "mean"]).to_string())


if __name__ == "__main__":
    main()
