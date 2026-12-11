# SMS checker v2: message-level scam detection (`ml/sms/`)

Run: `$env:UPI_CONFIG="config_v3.yaml"; venv312\Scripts\python.exe ml/sms/train_sms_model.py` (this file is written by it).

## Why
The old text model (`xgb_text.joblib`) was trained on v3 **transaction** labels. Most v3 fraud SMS are ordinary bank
debit alerts (mule, burst, stealth payments), so it learned "large amount = fraud", and since every safe v3 SMS
carried an amount, "no amount = phishing". Real OTP messages and large credits were flagged.
The SMS checker v2 answers a different question: **is the message itself a scam?**
Transaction fraud that looks like a normal alert is left to the full-context and pre-payment models.

## Data
- Training: 2,792 corpus SMS (train templates, `data/eval/sms_corpus.csv`) + 20,077 v3 SMS (train days,
  message labels: fraud AND request / alert text, or fake payment proof from a phone number). Validation (threshold):
  698 corpus + 4,925 v3 SMS.
- Corpus: 4,812 SMS in 19 families (2,807 safe, 2,005 scam);
  every third template of a family is used only for test set A.
- Features: 33 (`ml/sms/sms_features.py`); message length, raw amount and "no payee" were removed.
- 5 seeds (42-46); mean shown (PR-AUC sd in the csv); bands as in the API (High >= threshold,
  Medium >= min(0.2, threshold/2)). Seed-42 threshold 0.531. Old model threshold 0.908.

## Results (message labels)
| set | model | PR-AUC | scam recall (Medium+) | scam recall (High) | safe SMS flagged (Medium+) | safe SMS flagged (High) |
|---|---|---|---|---|---|---|
| A. corpus, unseen templates | old text model (v1) | 0.576 | 0.686 | 0.462 | 0.791 | 0.459 |
| A. corpus, unseen templates | SMS checker v2 | 0.980 | 0.912 | 0.865 | 0.063 | 0.029 |
| A. corpus, unseen templates | v2 + safe-message rule | 0.980 | 0.912 | 0.865 | 0.063 | 0.029 |
| B. v3 test days | old text model (v1) | 0.869 | 0.963 | 0.912 | 0.618 | 0.021 |
| B. v3 test days | SMS checker v2 | 0.962 | 0.950 | 0.950 | 0.000 | 0.000 |
| B. v3 test days | v2 + safe-message rule | 0.962 | 0.950 | 0.950 | 0.000 | 0.000 |
| C. seed_2500 | old text model (v1) | 0.785 | 0.905 | 0.676 | 0.666 | 0.064 |
| C. seed_2500 | SMS checker v2 | 0.986 | 0.988 | 0.937 | 0.029 | 0.023 |
| C. seed_2500 | v2 + safe-message rule | 0.986 | 0.988 | 0.937 | 0.029 | 0.023 |
| D. hand-written | old text model (v1) | 0.833 | 1.000 | 1.000 | 0.500 | 0.125 |
| D. hand-written | SMS checker v2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| D. hand-written | v2 + safe-message rule | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |

Set sizes: A 1,322 (526 scam),
B 4,998 (80 scam),
C 2,500 (556 scam), D 10 (2 scam).

## Unseen templates by family (seed 42, with the safe-message rule)
| label | family | rows | flagged Medium+ |
|---|---|---|---|
| 0 | app_payment | 93.000 | 0.000 |
| 0 | balance_info | 73.000 | 0.000 |
| 0 | bank_notice | 64.000 | 0.047 |
| 0 | bill_reminder | 100.000 | 0.490 |
| 0 | card_spend | 99.000 | 0.000 |
| 0 | credit_alert | 66.000 | 0.015 |
| 0 | debit_alert | 84.000 | 0.000 |
| 0 | mandate_emi | 53.000 | 0.000 |
| 0 | merchant_collect | 49.000 | 0.000 |
| 0 | otp | 66.000 | 0.000 |
| 0 | refund_credit | 49.000 | 0.000 |
| 1 | collect_receive | 82.000 | 0.366 |
| 1 | fake_care | 57.000 | 1.000 |
| 1 | fake_credit | 58.000 | 1.000 |
| 1 | job_investment | 47.000 | 1.000 |
| 1 | kyc_block | 81.000 | 0.988 |
| 1 | loan_bill_threat | 66.000 | 1.000 |
| 1 | otp_pin_share | 62.000 | 0.968 |
| 1 | prize_lottery | 73.000 | 1.000 |

## Hand-written check (seed 42 model)
| label | sms_text | old_band | new_band |
|---|---|---|---|
| 0 | Dear Customer, Rs.250.00 has been debited from A/c XX4521 to VPA zomat | Low | Low |
| 0 | INR 1,200.00 debited from HDFC Bank A/c **4521 on 11-12-26 to VPA rame | Low | Low |
| 0 | Sent Rs.500.00 From HDFC Bank A/C *4521 To RAHUL KUMAR On 11/12/26 Ref | Medium | Low |
| 0 | Your A/c XX4521 is credited with Rs.15000.00 on 11-12-26 by UPI Ref No | Medium | Low |
| 0 | Rs 2,499 spent on ICICI Bank Card XX1234 on 11-Dec-26 at AMAZON. Avl L | Low | Low |
| 0 | Your OTP for UPI PIN reset is 482913. Do not share it with anyone. -Ax | High | Low |
| 0 | Rs.25000.00 debited from A/c XX4521 to VPA landlord.rent@okicici on 01 | Medium | Low |
| 0 | Paid Rs.60 to CHAI POINT via PhonePe. UPI Ref 434512345678. | Low | Low |
| 1 | Dear user your SBI account will be blocked today. Update KYC immediate | High | High |
| 1 | You have received a collect request of Rs 5000 from refund.desk@ybl. A | High | High |

## Most important features (seed 42, gain share)
| feature | importance |
|---|---|
| s_is_debit | 0.184 |
| s_has_bank_ref | 0.176 |
| s_pin_to_receive | 0.119 |
| s_tollfree | 0.098 |
| s_link_any | 0.068 |
| s_alert_wording | 0.054 |
| s_sender_bank | 0.048 |
| s_sender_phone | 0.044 |
| s_refund_word | 0.033 |
| s_dont_share | 0.032 |

## Limits
All sets except D are generated; D has only 10 messages, written by us while the features were designed, so
D is a sanity check, not a blind test. On the unseen templates two families stay weak (table above): credit-card
statement / postpaid bill reminders are often flagged, and "accept the request to get money" scams without the word
PIN are often missed. They were left as they are so that set A stays an honest held-out test. The safe-message rule
changed no result on these sets (the model already scored those messages Low); it stays as a guard for formats the
corpus does not cover. The old model's numbers here use message labels, so they differ from
`docs/v3/results_seed2500.md`, which used transaction labels. The corpus follows public formats of
bank, UPI-app and scam SMS, but a set of real, labelled SMS from phones is still needed before any claim about real
messages. Set B's scam messages come from the same v3 templates as its training days, so B is the easiest set.
