# Pre-payment check: `POST /api/precheck` (Phases 3 + 4)

Scores a payment **before the user enters the PIN** (QR code, payment link, collect request, typed UPI id).
There is no transaction SMS at that moment, so it uses a dedicated model trained only on what is known then.

## Request
```json
POST /api/precheck
{"user_id": "U0042", "payee_vpa": "refunddesk12@upi", "amount": 25000, "channel": "collect",
 "app": "GPay", "device_id": "D0042", "text": "Approve to receive your refund"}
```
| field | required | meaning |
|---|---|---|
| user_id, payee_vpa, amount | yes | payer, UPI id being paid, amount in Rs |
| channel | no (manual) | qr / link / collect / manual |
| app, device_id | no | UPI app and phone; used by the app and "accounts on this device" features |
| user_vpa | no | payer's own UPI id (v3 data: tracks money a payee sends on) |
| text | no | message shown with it; used by the fraud-type rules, not by the model |
| timestamp | no (now) | replay a past payment (demo / tests) |
| record | no (true) | add this attempt to the live history; false = score only |

The response is the same `AnalyzeResponse` as the other modes (`mode: "precheck"`): risk score and band, SHAP
reasons in plain words, fraud type and advice for Medium or higher, payee reputation, latency. It is stored like
every other check (history, review queue, live alerts).

## How it works
1. **Live features**: the 14 history + graph features (15 on v3) come from the Redis feature store
   (`backend/services/features.py`, `docs/feature_store.md`), read before the attempt is recorded.
2. **Payment features**: amount, hour, day, night flag, scam-looking payee name, UPI app (+ channel on v3).
3. **Model**: `xgb_precheck.joblib` (`ml/train_precheck_model.py`), XGBoost trained on payments only, with the
   same time split as every other model.
4. **Calibration + thresholds** (guide 4.1): isotonic regression on the validation days; High = score where
   validation precision reaches 0.8, Medium = highest score where recall is still >= 0.9.
5. **Reasons**: SHAP TreeExplainer, worded for the value ("7.8x your usual amount", "First payment to this person",
   "3 other payments from you in the last 10 minutes").
6. **Fraud type + advice**: rules (a collect channel counts as a collect request) > `cat_precheck` classifier >
   SHAP fallback, then the playbook.

At startup the API loads the dataset history into the feature store in the background (about 8 s for v2,
13 s for v3 with in-memory Redis; a real Redis keeps it). Until then `/api/precheck` answers 503 with Retry-After.
Set `FEATURE_STORE_PRELOAD=0` to skip the load. The phone app should **fail open**: if there is no answer
within about 1 s, show "couldn't verify, be careful" and let the user continue.

## Results
| | v2 (90 days) | v3 (180 days, label noise) |
|---|---|---|
| precheck model PR-AUC (3 seeds) | 0.971 | 0.696 |
| full A+B+C model on the same payments (needs the SMS) | 0.992 | 0.720 |
| recall / precision at High | 0.977 / 0.814 | 0.645 / 0.843 |
| end-to-end check: API features vs offline | 0 mismatches of 62,140 | 0 mismatches of 139,376 |
| API score vs offline model | identical | identical |
| server latency per check, p50 / p95 | 5.0 / 7.0 ms | 7.2 / 12.0 ms |

Reports: `docs/results_precheck.md`, `docs/results_precheck_check.md` (and the same in `docs/v3/`).
Checking before the SMS exists costs little: 0.021 PR-AUC on v2, 0.024 on v3.

## Open points
- **Medium band on v3.** The guide's rule (Medium = recall >= 0.9) puts 70% of v3 payments in Medium, because
  2% label noise makes 90% recall expensive. A real app needs an alert budget (for example Medium = recall 0.8,
  or at most 10-15% of payments). On v2 Medium and High coincide, so there is no Medium band.
- **Dates in the demo.** The dataset ends on 29 June 2026; a check made "now" sees a gap of months since the
  user's last payment. Use `timestamp` to replay inside the data period.
- Live GraphSAGE score (Pareekshit's `ml/graph/live_score.py`) is not fused in yet.
