# SMS parser accuracy and train/serve parity

Script: `ml/evaluation/parser_eval.py`. Parser: `backend/services/sms_parser.py` (regex).

## 1. Hand-checked SMS, parser v1 (before) vs v3 (now)
Two hand-labelled sets in formats the generator does not produce (other banks' wording, wallets, billers,
mandates, Hindi / Hinglish, scams), labelled with the rules at the top of the script:

- **Tuning set** (`data/eval/sms_parser_gold.csv`, 50 SMS): written first; the v1 errors on it were used to
  write the v2 fixes, so its v2 score is optimistic.
- **Holdout set** (`data/eval/sms_parser_holdout.csv`, 30 SMS): written after the fixes and not used to change
  the parser. Its author knew the v2 rules, so it is not fully blind; a set written by a teammate would be better.

| metric | tuning v1 | tuning v3 | holdout v1 | holdout v3 |
|---|---|---|---|---|
| amount | 0.98 | 1.00 | 0.97 | 1.00 |
| vpa | 0.96 | 1.00 | 1.00 | 1.00 |
| txn_type | 0.74 | 0.96 | 0.60 | 0.77 |
| link_or_phone | 0.90 | 1.00 | 0.93 | 1.00 |
| urgent | 0.88 | 1.00 | 0.80 | 0.80 |
| all five fields | 0.58 | 0.96 | 0.53 | 0.67 |
| link/phone precision | 0.80 | 1.00 | 0.89 | 1.00 |
| link/phone recall | 0.86 | 1.00 | 0.89 | 1.00 |
| urgent precision | 1.00 | 1.00 | 0.75 | 0.67 |
| urgent recall | 0.45 | 1.00 | 0.38 | 0.50 |

Holdout v3 by style:

| style | n | all fields correct (v3) |
|---|---|---|
| app | 2 | 1.00 |
| bank | 12 | 0.75 |
| biller | 1 | 1.00 |
| hinglish | 1 | 0.00 |
| scam | 12 | 0.50 |
| wallet | 2 | 1.00 |

Remaining v3 errors on the holdout set:

| id | field | expected | parsed | sms |
|---|---|---|---|---|
| H05 | txn_type | alert | unknown | Dear customer, your electricity bill payment is pending. Power cut ton |
| H05 | urgent | 1 | 0 (score 1) | Dear customer, your electricity bill payment is pending. Power cut ton |
| H15 | txn_type | unknown | request | Dear Customer, UPI collect request for Rs 1,999.00 from flipkart.pay@i |
| H15 | urgent | 0 | 1 (score 4) | Dear Customer, UPI collect request for Rs 1,999.00 from flipkart.pay@i |
| H17 | txn_type | debit | unknown | Aapke account se Rs 1,500 debit hua hai. Agar aapne nahi kiya to turan |
| H17 | urgent | 0 | 1 (score 3) | Aapke account se Rs 1,500 debit hua hai. Agar aapne nahi kiya to turan |
| H18 | urgent | 1 | 0 (score 1) | Your SBI credit card reward points (7,450) expire tonight. Redeem now: |
| H21 | urgent | 1 | 0 (score 1) | Electricity Dept: your meter will be disconnected today. Contact 62990 |
| H23 | txn_type | alert | unknown | Pay Rs 1 to test@paytm to activate your free Netflix for 1 year. Offer |
| H24 | txn_type | debit | unknown | Your txn of INR 640.00 at AMAZON via UPI is successful. Ref 4455998877 |
| H25 | urgent | 1 | 0 (score 1) | Your PhonePe account KYC pending. Complete in 24 hrs or account will b |
| H29 | txn_type | alert | unknown | Hello, your son is arrested. Send Rs 50,000 to police.help@ybl urgentl |
| H30 | txn_type | unknown | request | UPI-Mandate: Rs 2,499 will be debited on 01-11-26 for youtube.premium@ |

v1 errors on the tuning set (what the fixes were written from):

| id | field | expected | parsed | sms |
|---|---|---|---|---|
| G03 | link_or_phone | 0 | 1 | ₹2,000 sent to amit.p@paytm from your Paytm wallet. Order ID 987650123 |
| G05 | link_or_phone | 0 | 1 | You've received ₹350 from 9876543210@ybl. UPI Ref: 427812345678 |
| G06 | amount | 799.0 | none | Your a/c XX5566 is debited by 799.00 for UPI txn to netflix@icici. Ref |
| G07 | txn_type | unknown | debit | Payment of INR 15,000 to VPA electricity.board@sbi failed. Amount will |
| G09 | urgent | 1 | 0 (score 1) | ALERT: Your SBI YONO account will be blocked today. Update PAN at http |
| G10 | txn_type | alert | unknown | Dear user, your electricity connection will be disconnected tonight at |
| G11 | txn_type | alert | unknown | Congratulations! You have won Rs 25,00,000 in KBC lottery. To claim, c |
| G14 | txn_type | alert | debit | Hi, I sent Rs 5000 to your number by mistake. Please return it to rake |
| G15 | vpa | shop.kirana@okaxis | support@axisbank | For queries mail support@axisbank.com. Rs 300.00 debited from A/c XX77 |
| G17 | urgent | 1 | 0 (score 1) | Aapka KYC expire ho gaya hai, account band ho jayega. Turant call kare |
| G18 | txn_type | debit | unknown | आपके खाते XX4455 से ₹1,500 डेबिट किए गए, VPA medical.store@ybl. UPI Re |
| G21 | txn_type | alert | debit | Your account will be blocked in 30 minutes. Share the OTP sent to you  |
| G21 | urgent | 1 | 0 (score 1) | Your account will be blocked in 30 minutes. Share the OTP sent to you  |
| G26 | txn_type | alert | unknown | Your PAN card is not linked. Your bank a/c will be frozen. Click rb.gy |
| G26 | link_or_phone | 1 | 0 | Your PAN card is not linked. Your bank a/c will be frozen. Click rb.gy |
| G26 | urgent | 1 | 0 (score 1) | Your PAN card is not linked. Your bank a/c will be frozen. Click rb.gy |
| G27 | txn_type | alert | unknown | Get instant loan of Rs 50,000 at 0% interest. Apply now: http://quickl |
| G33 | txn_type | unknown | debit | Your gas cylinder booking no 4455 is confirmed. Amount Rs 903 to be pa |
| G35 | link_or_phone | 0 | 1 | Rs.15,500 debited from A/c XX2201 to VPA 8899001122@paytm. UPI Ref 445 |
| G39 | txn_type | alert | unknown | Dear SBI user, your YONO points worth Rs 9,870 expire today. Redeem: h |
| G39 | urgent | 1 | 0 (score 1) | Dear SBI user, your YONO points worth Rs 9,870 expire today. Redeem: h |
| G44 | vpa | zomato.upi@icici | upi-zomato-zomato.upi@icici | INR 3,200 debited from your account XX6677 towards UPI-ZOMATO-zomato.u |
| G47 | txn_type | alert | unknown | Customer care: call +91 98100 22334 for help with your failed UPI tran |
| G47 | link_or_phone | 1 | 0 | Customer care: call +91 98100 22334 for help with your failed UPI tran |
| G49 | txn_type | alert | unknown | Win iPhone 16! Pay Rs 99 registration to luckydraw.win@ybl. Offer ends |
| G49 | urgent | 1 | 0 (score 1) | Win iPhone 16! Pay Rs 99 registration to luckydraw.win@ybl. Offer ends |
| G50 | txn_type | debit | unknown | Debit alert: Rs 6,000.00 withdrawn at ATM S1AN0012 on 10-10-26. Avl ba |

## 1b. Blind set (new formats only)
`data/eval/sms_parser_blind.csv`, 30 SMS in formats that are in neither set above: amounts in lakh
(`Rs 2.5 lakh`, `Rs 1,25,000`), postpaid / utility / card bills, Hindi-English mixes (romanised and Devanagari) and
collect / AutoPay requests. Labelled with the same rules before the parser was run on them (Pareekshit).
Parser v2 was scored on it blind; **v3 (10 Dec 2026) was then written from those errors**, so the v3 column is a
tuning score, not a blind one. A new blind set written by someone else is needed for an honest v3 number.

| metric | v2 (blind, before the fixes) | v3 (after; no longer blind) |
|---|---|---|
| amount | 0.80 | 1.00 |
| vpa | 1.00 | 1.00 |
| txn_type | 0.60 | 1.00 |
| link_or_phone | 0.93 | 1.00 |
| urgent | 0.83 | 0.93 |
| all five fields | 0.33 | 0.93 |
| link/phone precision | 1.00 | 1.00 |
| link/phone recall | 0.80 | 1.00 |
| urgent precision | 0.60 | 0.75 |
| urgent recall | 0.50 | 1.00 |

Parser v3 vs v2 on every generated SMS - number of rows where a field changed (must be 0 for the fields the text
model uses: amount, vpa, contains_url_or_phone, urgency_score):

| dataset | SMS | amount | vpa | txn_type | contains_url_or_phone | urgency_score |
|---|---|---|---|---|---|---|
| `upi_v2.csv` | 15,000 | 0 | 0 | 0 | 0 | 0 |
| `upi_v3.csv` | 30,000 | 0 | 0 | 0 | 0 | 0 |
| `upi_v3_stream.csv` | 45,200 | 0 | 0 | 0 | 0 | 0 |

v2 errors on the blind set before the fixes (25 field errors):

| id | field | expected | parsed | sms |
|---|---|---|---|---|
| B01 | amount | 250000.0 | 2.5 | Rs 2.5 lakh debited from A/c XX4410 on 05-Dec-26 to VPA sharma.builder |
| B03 | amount | 500000.0 | 5.0 | Congratulations! You have won Rs 5 Lakh in KBC Lucky Draw. To claim, p |
| B03 | urgent | 1 | 0 (score 1) | Congratulations! You have won Rs 5 Lakh in KBC Lucky Draw. To claim, p |
| B04 | amount | 120000.0 | 1.2 | You paid ₹1.2 lakh to Gupta Jewellers (guptajewellers@axl) using Phone |
| B05 | txn_type | debit | unknown | Rs.3,00,000/- transferred from your SBI a/c XX2290 to sunita.das@oksbi |
| B07 | txn_type | unknown | debit | Your Airtel Postpaid bill of Rs 1,249.00 for 9812345678 is due on 15-D |
| B08 | txn_type | unknown | debit | Payment of Rs 899.00 received for your Jio Postpaid number 70XXXX1234  |
| B09 | txn_type | unknown | debit | Vi Postpaid: Bill amt Rs 649 overdue. Pay by today to avoid outgoing c |
| B09 | link_or_phone | 1 | 0 | Vi Postpaid: Bill amt Rs 649 overdue. Pay by today to avoid outgoing c |
| B09 | urgent | 1 | 0 (score 1) | Vi Postpaid: Bill amt Rs 649 overdue. Pay by today to avoid outgoing c |
| B11 | link_or_phone | 1 | 0 | BESCOM: Bill of Rs 2,315 for RR No. EL12345 generated. Due date 20-12- |
| B12 | txn_type | debit | unknown | Aapke khate XX5521 se Rs 750 kat gaye, UPI ID chai.wala@paytm ko 06/12 |
| B13 | txn_type | credit | unknown | Badhai ho! Aapke khate me Rs 2,000 jama hue, bheja hai mummy.verma@oka |
| B15 | txn_type | alert | unknown | Bhai galti se aapko Rs 5000 bhej diye, please wapas kar do 9876012345@ |
| B15 | urgent | 0 | 1 (score 3) | Bhai galti se aapko Rs 5000 bhej diye, please wapas kar do 9876012345@ |
| B16 | txn_type | debit | unknown | प्रिय ग्राहक, आपके खाते से ₹1,500 UPI द्वारा rohit.kumar@okicici को भे |
| B18 | urgent | 0 | 1 (score 3) | IRCTC has sent you a collect request of INR 1,845.50 from irctc@sbi. E |
| B19 | urgent | 1 | 0 (score 1) | Collect request: cashback.reward@upi is requesting Rs 4,999.00. Enter  |
| B22 | amount | 175000.0 | 1.75 | Rs 1.75 lakh auto-debit (NACH) scheduled on 10-Dec-26 for HDFC Home Lo |
| B23 | amount | 100000.0 | 1.0 | Aapke account XX3301 me Rs 1 lakh credit hue, from VPA property.deal@o |
| B23 | txn_type | credit | unknown | Aapke account XX3301 me Rs 1 lakh credit hue, from VPA property.deal@o |
| B25 | txn_type | unknown | credit | Payment of Rs 15,430.00 towards your ICICI Credit Card XX4005 received |
| B26 | txn_type | unknown | request | UPI collect request of Rs 2,200 from swiggy.refund@icici has been decl |
| B27 | amount | 1250000.0 | 12.5 | Rs 12.5 lakh received in your A/c XX0091 via UPI/IMPS from acmecorp.pa |
| B29 | txn_type | alert | unknown | Mummy: beta Rs 2000 bhej do, mera naya number 9988776655 hai, GPay kar |

v3 by style:

| style | n | amount | vpa | txn_type | link_or_phone | urgent | all five |
|---|---|---|---|---|---|---|---|
| collect | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 0.83 | 0.83 |
| hinglish | 8 | 1.00 | 1.00 | 1.00 | 1.00 | 0.88 | 0.88 |
| lakh | 9 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| postpaid | 7 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Remaining v3 errors on the blind set (2 field errors):

| id | field | expected | parsed | sms |
|---|---|---|---|---|
| B15 | urgent | 0 | 1 (score 3) | Bhai galti se aapko Rs 5000 bhej diye, please wapas kar do 9876012345@ |
| B18 | urgent | 0 | 1 (score 3) | IRCTC has sent you a collect request of INR 1,845.50 from irctc@sbi. E |

## 1c. Second blind set (the honest v3 number)
`data/eval/sms_parser_blind2.csv`, 30 SMS written by Ritesh on 11 Dec 2026 without looking at the parser:
other banks and wallets, UPI AutoPay / mandates, refunds, new urgency wording, Devanagari Hindi, Hinglish and scams,
labelled with the rules at the top of this script. **Parser v3 was not changed after seeing it**, so the v3 column is
a blind score.

| metric | v2 | **v3 (blind)** |
|---|---|---|
| amount | 1.00 | **1.00** |
| vpa | 1.00 | **1.00** |
| txn_type | 0.57 | **0.60** |
| link_or_phone | 0.97 | **1.00** |
| urgent | 0.83 | **0.83** |
| all five fields | 0.47 | **0.50** |
| link/phone precision | 1.00 | **1.00** |
| link/phone recall | 0.86 | **1.00** |
| urgent precision | 1.00 | **1.00** |
| urgent recall | 0.29 | **0.29** |

v3 by style:

| style | n | amount | vpa | txn_type | link_or_phone | urgent | all five |
|---|---|---|---|---|---|---|---|
| bank | 5 | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 | 0.80 |
| hindi | 4 | 1.00 | 1.00 | 0.75 | 1.00 | 0.75 | 0.50 |
| hinglish | 3 | 1.00 | 1.00 | 0.67 | 1.00 | 1.00 | 0.67 |
| mandate | 5 | 1.00 | 1.00 | 0.40 | 1.00 | 1.00 | 0.40 |
| refund | 4 | 1.00 | 1.00 | 0.50 | 1.00 | 1.00 | 0.50 |
| scam | 2 | 1.00 | 1.00 | 0.50 | 1.00 | 0.50 | 0.00 |
| urgency | 4 | 1.00 | 1.00 | 0.50 | 1.00 | 0.25 | 0.25 |
| wallet | 3 | 1.00 | 1.00 | 0.67 | 1.00 | 1.00 | 0.67 |

v3 errors on the second blind set (17 field errors; left unfixed so the score stays blind):

| id | field | expected | parsed | sms |
|---|---|---|---|---|
| N03 | txn_type | debit | unknown | Txn of Rs.1,149 done on AU Bank Debit Card XX2093 at RELIANCE TRENDS o |
| N06 | txn_type | credit | unknown | ₹1,000 added to your Amazon Pay balance as a refund for order 408-1123 |
| N08 | txn_type | credit | unknown | Rs 1,200.00 debited on 04-Dec-26 for failed UPI txn to cab.ola@axisban |
| N12 | txn_type | unknown | debit | Pre-debit notification: Rs 1,499.00 will be debited via UPI AutoPay on |
| N13 | txn_type | debit | request | Rs 2,950.00 debited from A/c XX8821 via UPI AutoPay (mandate ID MND778 |
| N14 | txn_type | unknown | request | Your UPI AutoPay mandate for Disney+ Hotstar (hotstar@icici) of Rs 299 |
| N15 | urgent | 1 | 0 (score 1) | Your electricity subsidy of Rs 2,500 is ready. Approve the AutoPay req |
| N16 | urgent | 1 | 0 (score 1) | Your HDFC NetBanking access will expire tonight. Re-verify your PAN to |
| N18 | txn_type | alert | unknown | Your credit card limit increase of Rs 75,000 is approved. Accept withi |
| N18 | urgent | 1 | 0 (score 1) | Your credit card limit increase of Rs 75,000 is approved. Accept withi |
| N19 | txn_type | alert | unknown | Sir your gas connection will be cut today evening. Pay pending Rs 812  |
| N19 | urgent | 1 | 0 (score 1) | Sir your gas connection will be cut today evening. Pay pending Rs 812  |
| N21 | urgent | 1 | 0 (score 1) | प्रिय ग्राहक, आपका बैंक खाता आज रात बंद कर दिया जाएगा। तुरंत अपना केवा |
| N22 | txn_type | request | unknown | UPI ऑटोपे: jiohotstar@axl के लिए ₹149 हर महीने कटेंगे। स्वीकार करने के |
| N26 | txn_type | alert | unknown | Aapka bijli connection 2 ghante me kat jayega. Turant bill update karn |
| N28 | txn_type | debit | unknown | Fi: You spent ₹1,075.20 at uber.india@axisbank using UPI from your Fed |
| N29 | txn_type | alert | unknown | Work from home job: earn Rs 3,000 daily by liking videos. Pay Rs 200 j |

## 2. Agreement with the generator on all 15,000 dataset SMS
| check | rows | agreement |
|---|---|---|
| amount within Rs 1 (rows with amount > 0) | 14783 | 1.000 |
| no amount found (rows with amount = 0) | 217 | 1.000 |
| payee UPI id exact (rows whose SMS shows it) | 14424 | 1.000 |
| contains_url_or_phone | 15000 | 1.000 |
| urgency_score (1-5) exact | 15000 | 1.000 |

v1 and the current parser (v3) give identical amount, UPI id, link/phone and urgency (the fields the text model uses) on
**1.0000** of the dataset SMS, so the fixes do not change what the models were trained on. All five
fields are identical on 0.9976; the only changes are `txn_type`
(Phishing: unknown -> alert (36)).

359 rows have a payee in the data that does **not** appear in the SMS text
(Legit Bill Reminder: 359).

## 3. Train/serve parity of the text model's 10 features
Live = what `/api/analyze-sms` builds from the parsed SMS. Trained-on = `features.csv`, built from the
generator's columns. Same 15,000 SMS.

| feature | rows that differ | match |
|---|---|---|
| a_amount | 0 | 1.000 |
| a_log_amount | 33 | 0.998 |
| a_sms_len | 0 | 1.000 |
| a_contains_url_or_phone | 0 | 1.000 |
| a_urgency | 0 | 1.000 |
| a_has_pin_word | 0 | 1.000 |
| a_has_request_word | 0 | 1.000 |
| a_has_refund_word | 0 | 1.000 |
| a_vpa_missing | 359 | 0.976 |
| a_vpa_scam_word | 0 | 1.000 |

Text-model score: mean |difference| 0.0001, max 0.350.
Risk band changes on **1 of 15,000 SMS (0.01%)**.
Test-period PR-AUC of the text model: 0.916 on trained-on features, 0.916 on live parser features.

| trained-on band | High | Low | Medium |
|---|---|---|---|
| High | 1262 | 0 | 0 |
| Low | 0 | 12004 | 0 |
| Medium | 0 | 1 | 1733 |
