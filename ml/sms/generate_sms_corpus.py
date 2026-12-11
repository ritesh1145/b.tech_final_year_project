"""
generate_sms_corpus.py - realistic bank / UPI SMS for the SMS checker (message-level labels).

Why: the v3 dataset labels a TRANSACTION as fraud (mule, burst, stealth payments) even when its SMS is an ordinary
bank debit alert, and all its safe SMS come from a few templates that always carry an amount. A model trained on
that learned "large amount = fraud" and "no amount = phishing", so real OTP messages and large credits were flagged.
This corpus asks a different question: is the MESSAGE itself a scam?

  label 1  the text tries to trick the reader (KYC / block threats, prize, job, collect request "to receive",
           OTP or PIN sharing, fake credit "sent by mistake", fake customer care, loan / courier / bill threats)
  label 0  what banks, UPI apps and billers really send (debit / credit alerts in many bank formats, card spends,
           ATM, OTPs, balance, mandates, bill reminders, merchant collect requests, refunds, security notices)

Each family has several templates. Templates are split by index: every third one (index % 3 == 2) is only used
for the TEST rows, so the test set measures wording the model never saw. Amounts are drawn from the same wide
range for both labels, so the amount alone does not decide.

All messages follow the public formats of Indian bank, UPI-app and biller SMS and of scams reported to banks
and the cyber-crime portal; they are still synthetic. A real labelled set is the next step (docs/results_sms_v2.md).

Run:  python ml/sms/generate_sms_corpus.py     -> data/eval/sms_corpus.csv
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "sms_corpus.csv"
rng = random.Random(7)
nrng = np.random.default_rng(7)

BANKS = [("SBI", "SBIUPI", "sbi.co.in"), ("HDFC Bank", "HDFCBK", "hdfcbank.com"), ("ICICI Bank", "ICICIT", "icicibank.com"),
         ("Axis Bank", "AXISBK", "axisbank.com"), ("Kotak Bank", "KOTAKB", "kotak.com"), ("PNB", "PNBSMS", "pnbindia.in"),
         ("Bank of Baroda", "BOBTXN", "bankofbaroda.in"), ("Canara Bank", "CANBNK", "canarabank.com"),
         ("Union Bank", "UNIONB", "unionbankofindia.co.in"), ("IDFC FIRST", "IDFCFB", "idfcfirstbank.com")]
PREFIX = ["AD", "VM", "JD", "AX", "BP", "VK", "JM", "TX", "BZ", "CP"]
MERCHANTS = ["zomato@hdfcbank", "swiggy@icici", "blinkit@ybl", "amazon@apl", "flipkart@axisbank", "irctc@sbi",
             "bigbasket@ybl", "jiomart@icici", "myntra@icici", "uber@axisbank", "ola@icici", "bookmyshow@hdfcbank",
             "airtel@ybl", "bescom@sbi", "dmart@ybl", "apollopharmacy@icici", "netflix@hdfcbank", "rapido@ybl"]
MNAMES = ["ZOMATO", "SWIGGY", "BLINKIT", "AMAZON", "FLIPKART", "IRCTC", "BIGBASKET", "JIOMART", "MYNTRA", "UBER",
          "DMART", "APOLLO PHARMACY", "RELIANCE TRENDS", "CHAI POINT", "SHARMA STORES", "GUPTA MEDICAL", "HP PETROL PUMP"]
PEOPLE = ["RAHUL KUMAR", "PRIYA SHARMA", "AMIT SINGH", "NEHA GUPTA", "SURESH YADAV", "ANJALI VERMA", "MOHD IMRAN",
          "KAVITA DEVI", "ROHIT JAIN", "POOJA MEHTA", "VIKRAM REDDY", "SNEHA NAIR"]
HANDLES = ["okaxis", "oksbi", "okhdfcbank", "okicici", "ybl", "paytm", "ibl", "axl"]
SCAM_VPAS = ["refund.desk", "cashback.reward", "kyc.update", "sbi.helpdesk", "winprize", "rewards.claim", "support.care",
             "customer.refund", "verify.account", "loan.approval", "bonus.credit", "electricity.dept"]
SHORT = ["bit.ly/{c}", "tinyurl.com/{c}", "rb.gy/{c}", "cutt.ly/{c}", "is.gd/{c}", "wa.me/91{p}", "t.me/{c}"]
FAKE_SITES = ["sbi-kyc-update.in", "hdfc-netbanking-verify.com", "icici-reward-points.online", "pm-kisan-help.site",
              "bescom-bill-update.xyz", "indiapost-track.info", "kbc-lottery-winner.co", "axis-card-limit.top",
              "income-tax-refund.link", "paytm-kyc-online.net", "free-recharge-offer.site", "jio-reward.in"]
OFFICIAL_LINKS = ["https://{d}", "www.{d}", "https://{d}/upi", "{d}/block"]


def amt(lo=1, hi=200000):
    """Wide log-uniform amounts for both labels, rounded like real alerts."""
    a = float(np.exp(nrng.uniform(np.log(lo), np.log(hi))))
    return round(a) if rng.random() < 0.45 else round(a, 2)


def fmt_amt(a):
    s = f"{a:,.2f}" if isinstance(a, float) and a != int(a) else f"{int(a):,}"
    if rng.random() < 0.5:
        s = s.replace(",", "")
    if rng.random() < 0.3 and "." not in s:
        s += ".00"
    return s


def code(n=6):
    return "".join(rng.choice("abcdefghijkmnpqrstuvwxyz23456789") for _ in range(n))


def phone():
    return rng.choice("6789") + "".join(rng.choice("0123456789") for _ in range(9))


def ctx():
    bank, hdr, dom = rng.choice(BANKS)
    p = rng.choice(PEOPLE)
    first = p.split()[0].lower()
    d, m = rng.randint(1, 28), rng.randint(1, 12)
    a = amt()
    return {
        "bank": bank, "dom": dom, "hdr": f"{rng.choice(PREFIX)}-{hdr}", "amt": fmt_amt(a), "amt2": fmt_amt(amt(500, 300000)),
        "small": fmt_amt(amt(1, 99)), "acct": str(rng.randint(1000, 9999)), "ref": str(rng.randint(10**11, 10**12 - 1)),
        "date": rng.choice([f"{d:02d}-{m:02d}-26", f"{d:02d}/{m:02d}/26", f"{d:02d}-{['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][m-1]}-26", f"{d:02d}{['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC'][m-1]}26"]),
        "time": f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}", "merchant": rng.choice(MERCHANTS),
        "mname": rng.choice(MNAMES), "person": p, "pvpa": f"{first}{rng.choice(['', '.', '_'])}{rng.randint(1, 9999)}@{rng.choice(HANDLES)}",
        "svpa": f"{rng.choice(SCAM_VPAS)}{rng.randint(1, 99)}@{rng.choice(HANDLES)}", "otp": str(rng.randint(100000, 999999)),
        "bal": fmt_amt(amt(100, 500000)), "phone": phone(), "toll": rng.choice(["18002586161", "1800 2662", "18001035577", "18004251234", "1800-209-4324"]),
        "link": rng.choice(SHORT).format(c=code(), p=phone()), "fake": "http://" + rng.choice(FAKE_SITES) + rng.choice(["", "/kyc", "/login", "/claim", "/" + code(5)]),
        "official": rng.choice(OFFICIAL_LINKS).format(d=dom), "card": str(rng.randint(1000, 9999)),
        "app": rng.choice(["PhonePe", "Google Pay", "Paytm", "BHIM", "CRED", "Amazon Pay"]),
        "biller": rng.choice(["Airtel", "Jio", "BESCOM", "Tata Power", "Vi", "BSES Rajdhani", "MSEDCL", "Adani Electricity"]),
        "due": f"{rng.randint(1, 28):02d}-{rng.randint(1, 12):02d}-26", "loan": fmt_amt(amt(20000, 500000)),
        "emi": fmt_amt(amt(500, 40000)), "name": rng.choice(["Customer", "User", "Sir/Madam", p.title()]),
    }


# ---------------- safe messages (label 0) ----------------
SAFE = {
    "debit_alert": [
        "Dear Customer, Rs.{amt} has been debited from A/c XX{acct} to VPA {merchant} on {date}. UPI Ref:{ref}. Not you? Call {toll} - {bank}",
        "INR {amt} debited from {bank} A/c **{acct} on {date} to VPA {pvpa} (UPI Ref No {ref}). Not you? Call {toll} to block UPI",
        "Sent Rs.{amt} From {bank} A/C *{acct} To {person} On {date} Ref {ref} Not You? Call {toll}/SMS BLOCK UPI to {phone}",
        "A/c XX{acct} debited by Rs.{amt} on {date} trf to {mname} Refno {ref}. If not u? call {toll}. -{bank}",
        "Your a/c no. XXXXXXXX{acct} is debited for Rs.{amt} on {date} and credited to a/c no. XXXXXXXX{card} (UPI Ref no {ref}) -{bank}",
        "Money Transfer:Rs {amt} from {bank} a/c **{acct} on {date} to {person} UPI: {ref}. Not you? Call {toll}",
        "UPI txn of Rs {amt} from your A/c XX{acct} to {merchant} is successful on {date} {time}. Ref {ref}. Avl Bal Rs {bal}. -{bank}",
        "Rs.{amt} debited from A/c XX{acct} on {date}. Info: UPI/P2M/{ref}/{mname}. Avl bal: INR {bal}. Not you? SMS BLOCK {acct} to {phone} -{bank}",
        "{bank}: Rs {amt} paid to {person} ({pvpa}) from a/c XX{acct} on {date}. UPI Ref {ref}. Call {toll} if not done by you.",
    ],
    "app_payment": [
        "Paid Rs.{amt} to {mname} via {app}. UPI Ref {ref}.",
        "You paid Rs {amt} to {person} using {app}. UPI transaction ID {ref}.",
        "Payment of Rs.{amt} to {merchant} successful. Txn ID {ref}. Thank you for using {app}.",
        "Rs.{amt} sent to {pvpa} successfully via {app} on {date}. UPI Ref No. {ref}",
        "{app}: Your payment of Rs {amt} to {mname} is successful. Reference {ref}.",
        "Transaction successful! Rs {amt} paid to {mname} from {bank} XX{acct}. UPI ID {ref}",
    ],
    "credit_alert": [
        "Your A/c XX{acct} is credited with Rs.{amt2} on {date} by UPI Ref No {ref} from {pvpa}. -{bank}",
        "Dear Customer, Acct XX{acct} is credited with Rs {amt2} on {date} from {person}. UPI:{ref} -{bank}",
        "Rs.{amt2} credited to A/c XX{acct} on {date} by NEFT/SALARY/{mname}. Avl Bal Rs.{bal} -{bank}",
        "INR {amt2} credited to your {bank} A/c XX{acct} on {date} towards IMPS Ref {ref} from {person}. Avl Bal INR {bal}",
        "Received Rs.{amt2} in your {bank} a/c XX{acct} from {person} ({pvpa}) on {date}. UPI Ref {ref}.",
        "A/c *{acct} Credited for Rs:{amt2} on {date} {time} by Mob Bk ref no {ref} Avl Bal Rs:{bal}. -{bank}",
        "{app}: Rs {amt} received from {person}. Money added to {bank} account XX{acct}.",
    ],
    "refund_credit": [
        "Refund of Rs.{amt} from {mname} credited to your A/c XX{acct} on {date}. Ref {ref}. -{bank}",
        "Rs {amt} cashback from {app} credited to your bank account XX{acct}. UPI Ref {ref}",
        "Your refund of Rs.{amt} for order cancelled on {mname} has been processed to your {bank} a/c XX{acct}. It may take 3-5 working days.",
        "Rs.{small} cashback won on your payment to {mname} has been credited to your {app} wallet.",
        "IRCTC refund of Rs {amt} credited to {bank} A/c XX{acct} on {date}. PNR cancellation ref {ref}.",
    ],
    "card_spend": [
        "Rs {amt} spent on {bank} Card XX{card} on {date} at {mname}. Avl Lmt: Rs {bal}. If not you, call {toll}/SMS BLOCK {card} to {phone}",
        "Alert: You've spent INR {amt} on your {bank} credit card ending {card} at {mname} on {date} {time}. Avl limit INR {bal}.",
        "Txn of Rs.{amt} done on {bank} Debit Card XX{card} at {mname} on {date}. Not you? Call {toll}",
        "Thank you for using {bank} Card XX{card} for Rs.{amt} at {mname} on {date}. Avl Limit Rs.{bal}.",
        "ATM withdrawal of Rs.{amt} from A/c XX{acct} on {date} {time} at ATM ID {card}. Avl Bal Rs.{bal}. Not you? Call {toll} -{bank}",
        "Rs.{amt} withdrawn at {bank} ATM from A/c XX{acct} on {date}. Bal Rs.{bal}. If not done by you, block card: {toll}",
    ],
    "otp": [
        "{otp} is your OTP for UPI PIN reset. Do not share it with anyone. -{bank}",
        "Your OTP for transaction of Rs.{amt} at {mname} is {otp}. Valid for 10 mins. Never share your OTP with anyone. -{bank}",
        "{otp} is the OTP to login to {app}. Do not share this OTP with anyone, {app} never asks for it.",
        "OTP is {otp} for your {bank} NetBanking login. Do not disclose OTP to anyone. Bank never calls for OTP.",
        "Use OTP {otp} to verify your mobile number on {app}. Valid for 5 minutes. Do NOT share.",
        "{otp} is OTP to add your {bank} card XX{card} on {app}. OTPs are SECRET. DO NOT share with anyone.",
        "Dear Customer, {otp} is your one time password for UPI registration on {app}. Do not share it. -{bank}",
    ],
    "balance_info": [
        "Avl bal in A/c XX{acct} as on {date} is Rs.{bal}. -{bank}",
        "Your {bank} A/c XX{acct} balance is INR {bal} as of {date} {time}. Download the {bank} app to see your statement.",
        "Dear Customer, the minimum balance charge of Rs.{small} has been levied on A/c XX{acct} for {date}. -{bank}",
        "Your cheque no {card} for Rs {amt} has been cleared from A/c XX{acct} on {date}. -{bank}",
        "Your fixed deposit of Rs.{amt2} in A/c XX{acct} has been renewed on {date}. -{bank}",
    ],
    "mandate_emi": [
        "AutoPay mandate for Rs.{emi} towards {mname} has been successfully created on your {bank} A/c XX{acct} via {app}.",
        "Rs.{emi} will be debited from your A/c XX{acct} on {due} for EMI of loan ending {card}. Keep sufficient balance. -{bank}",
        "Your EMI of Rs.{emi} for loan a/c XX{card} has been debited on {date}. -{bank}",
        "UPI AutoPay: Rs.{emi} debited for NETFLIX subscription from A/c XX{acct} on {date}. To revoke visit the {app} app.",
        "Your SIP of Rs.{emi} in {mname} Fund has been processed on {date} from A/c XX{acct}.",
    ],
    "bill_reminder": [
        "Reminder: Your {biller} bill of Rs{amt} is due on {due}. Pay via any UPI app to avoid late fee.",
        "Dear Customer, your {biller} bill of Rs.{amt} for this month has been generated. Due date {due}. Ignore if paid.",
        "Your {bank} Credit Card statement: Total due Rs.{amt}, Min due Rs.{small}, due by {due}. Pay at {official}",
        "Payment of Rs.{amt} received towards your {biller} account. Thank you.",
        "{biller}: Your recharge of Rs.{amt} is successful. Validity till {due}.",
        "Your {biller} postpaid bill of Rs {amt} is due on {due}. Pay on the {biller} app or any UPI app.",
    ],
    "merchant_collect": [
        "{mname} has sent a collect request of Rs.{amt}. Approve to pay. Ignore if not initiated by you.",
        "You have a payment request of Rs {amt} from {merchant} for your order. Open {app} to pay. Decline if you did not order.",
        "Collect request of Rs.{amt} from IRCTC for PNR booking. Approve in {app} within 10 minutes to complete the booking.",
        "Your payment request of Rs.{amt} to {person} has been declined.",
        "Rs.{amt} payment to {mname} failed. Any amount debited will be reversed within 3 working days. Ref {ref} -{bank}",
    ],
    "bank_notice": [
        "{bank} never asks for your OTP, PIN or password. Beware of fraud calls and links. Report fraud on 1930.",
        "Your KYC has been updated successfully for A/c XX{acct}. Thank you for banking with {bank}.",
        "Dear Customer, your new {bank} debit card XX{card} has been dispatched. Track at {official}",
        "Your registered mobile number has been updated for A/c XX{acct}. If not done by you, call {toll} immediately. -{bank}",
        "Login to {bank} NetBanking on {date} {time}. If this was not you, call {toll} to block access.",
        "Your request for cheque book on A/c XX{acct} is accepted. It will be delivered in 7 days. -{bank}",
        "Stay safe! Do not share your card details, UPI PIN or OTP with anyone claiming to be from {bank}.",
    ],
}

# ---------------- scam messages (label 1) ----------------
SCAM = {
    "kyc_block": [
        "Dear {name} your {bank} account will be blocked today. Update your KYC immediately click {fake}",
        "Your {bank} A/c has been suspended due to incomplete KYC. Click {link} to update PAN within 24 hours.",
        "URGENT: Your account XX{acct} will be blocked in 2 hours. Complete KYC verification at {fake} or call {phone}",
        "Dear customer your {bank} NetBanking is deactivated. Re-activate now: {fake}",
        "Aapka {bank} account aaj band ho jayega. KYC update ke liye turant {link} par click karein.",
        "Your PAN card is not linked with {bank} account. Account will be frozen. Link now {fake}",
        "{bank}: Your YONO / mobile banking is blocked. Verify Aadhaar & PAN at {fake} to unblock.",
        "ALERT! Your debit card XX{card} is blocked for security reasons. Call our officer on {phone} to unblock.",
        "Sir your account XX{acct} has unusual activity. To avoid freezing please verify details at {link}",
    ],
    "prize_lottery": [
        "Congratulations! You have won Rs.{amt2} in KBC lucky draw. To claim call {phone} or WhatsApp {link}",
        "You have won a reward of Rs {amt} from {app}. Claim now: {fake}",
        "Dear {name}, your mobile number won Rs.{amt2} in the Jio lucky draw. Pay registration fee Rs.{small} to claim.",
        "Congrats! Cashback of Rs.{amt} awaits you. Enter UPI PIN to receive. Request from {svpa}.",
        "Your {bank} reward points worth Rs.{amt} expire today. Redeem now {fake}",
        "You are selected for a free gift worth Rs {amt}. Pay only delivery charge Rs {small}: {link}",
        "Congratulations, you have won an iPhone in the Flipkart anniversary lucky draw. Claim before tonight {link}",
    ],
    "collect_receive": [
        "You have received a collect request of Rs {amt} from {svpa}. Approve and enter UPI PIN to receive your refund",
        "Payment request Rs.{amt} from {svpa}. Approve and enter UPI PIN to receive your cashback.",
        "{person} has requested Rs {amt}. Accept the request to get the money in your account.",
        "To receive Rs.{amt} for your OLX item, scan the QR and enter your UPI PIN. - Buyer {pvpa}",
        "Refund of Rs.{amt} initiated. Approve the request from {svpa} in {app} and enter PIN to receive money.",
        "Your electricity refund Rs {amt} is pending. Accept collect request from {svpa} to receive it.",
    ],
    "otp_pin_share": [
        "Dear customer, to cancel the unauthorized transaction of Rs.{amt} please share the OTP sent to you with our executive at {phone}.",
        "This is {bank} customer care. Your card XX{card} will be blocked. Share the OTP received to stop it.",
        "To complete your KYC our agent will call you. Please share the OTP {otp} and UPI PIN for verification.",
        "Your refund of Rs {amt} is ready. Reply with the OTP you just received to credit it to your account.",
        "Hi, I sent an OTP to your number by mistake, please forward it to me urgently, it is for my exam form.",
    ],
    "fake_credit": [
        "Rs.{amt2} credited to your A/c XX{acct}. This amount was sent by mistake, kindly return it to {pvpa} immediately.",
        "Dear sir, I transferred Rs {amt2} to your number by mistake. Please send it back to {phone}. Please help.",
        "Your A/c is credited with Rs.{amt2}. Balance will be updated after you confirm at {link}",
        "Rs.{amt} received from {person}. Click {link} to accept the payment into your account.",
        "Galti se aapke account me Rs {amt2} bhej diye hain, please wapas kar do {pvpa} par. Urgent hai.",
    ],
    "fake_care": [
        "Your account XX{acct} has been debited Rs.{amt} for annual card charges. If not done by you call {phone} to cancel and get refund.",
        "Amazon order of Rs {amt} placed from your account. If not you, call customer care {phone} immediately.",
        "Your {app} wallet will be suspended. Call {app} support desk {phone} to keep it active.",
        "Your subscription of Rs.{amt} will be auto renewed today. To cancel call {phone}.",
        "Dear {name}, your insurance policy bonus of Rs {amt2} is ready. Contact our officer {phone} to release.",
    ],
    "job_investment": [
        "Part time job! Earn Rs.{amt} daily by liking YouTube videos. WhatsApp {link}",
        "Hi, I am HR from Amazon. Work from home, salary Rs {amt2}/month. Join {link}",
        "Invest Rs {small}00 and get Rs {amt2} in 7 days. Guaranteed returns. Join our trading group {link}",
        "Your task commission Rs.{amt} is ready. Pay Rs {small} to unlock withdrawal at {fake}",
        "Daily profit 30% in crypto. Limited seats. Register now {fake}",
    ],
    "loan_bill_threat": [
        "Dear consumer your electricity power will be disconnected tonight at 9:30 pm because previous month bill was not updated. Call officer {phone}",
        "Your pre-approved loan of Rs.{loan} is ready. Pay processing fee Rs {small} to get it instantly: {link}",
        "Instant loan Rs {loan} approved without documents. Download app {fake}",
        "Your parcel is on hold at customs. Pay Rs.{small} clearance fee at {fake} or it will be returned.",
        "India Post: your package could not be delivered due to incomplete address. Update within 24 hours {fake}",
        "Income tax refund of Rs.{amt} approved. Verify your account number at {fake} to receive it.",
        "Your FASTag is blocked. Recharge via {link} to avoid penalty today.",
    ],
}


def senders(label, c):
    """Real messages come from DLT headers; scams mostly from phone numbers or look-alike ids. ~35% are pasted
    without a sender, so the model must work without it."""
    r = rng.random()
    if r < 0.35:
        return ""
    if label == 0:
        return c["hdr"] if rng.random() < 0.95 else c["phone"]           # a few genuine forwards from a person
    return rng.choice([c["phone"], "+91" + c["phone"], c["phone"], c["hdr"][:3] + rng.choice(["SBIINF", "KYCUPD", "REWARD", "HDFCCR", "BNKALT"])])


def build(n_per_family=260):
    rows = []
    for label, fams in ((0, SAFE), (1, SCAM)):
        for fam, temps in fams.items():
            for i in range(n_per_family):
                k = rng.randrange(len(temps))
                c = ctx()
                txt = temps[k].format(**c)
                if rng.random() < 0.15:
                    txt = txt.upper() if label == 0 and rng.random() < 0.5 else txt
                rows.append({"sms_text": txt, "sender_header": senders(label, c), "label": label, "family": fam,
                             "template": f"{fam}_{k}", "split": "test" if k % 3 == 2 else "train"})
    df = pd.DataFrame(rows).drop_duplicates("sms_text").sample(frac=1, random_state=7).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"saved {OUT}: {len(df)} SMS, scam share {df.label.mean():.3f}")
    print(df.groupby(["split", "label"]).size().to_string())
