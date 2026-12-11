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
| user_id, payee_vpa, amount | yes | payer, UPI id being paid, amount in Rs. Since 11 Dec 2026 the call needs a signed-in account: a normal user is always checked as the UPI user id linked to the account (their `user_id` is ignored if one is linked); analysts and admins may pass any dataset user |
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
3. **Model**: `xgb_precheck.joblib` (`ml/train_precheck_model.py`, version `xgb-precheck-v2`), XGBoost trained on
   payments only, with the same time split as every other model. Its settings are in the config (`xgb.precheck`),
   chosen on the validation days by `ml/tune_xgb.py` (`docs/v3/results_tuning.md`).
4. **Calibration + thresholds** (guide 4.1): isotonic regression on the validation days, then the shared rule in
   `ml/risk.py` (config `risk:`): High = score where validation precision reaches 0.8; Medium = highest score where
   recall is still >= 0.9, **capped so at most 10% of validation payments are Medium or higher** (alert budget).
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
| precheck model PR-AUC (5 seeds, tuned on v3) | 0.973 | 0.713 |
| full A+B+C model on the same payments (needs the SMS) | 0.992 | 0.738 |
| recall / precision at High | 0.978 / 0.822 | 0.666 / 0.766 |
| recall / precision at Medium or higher | same as High (no Medium band) | 0.720 / 0.486 |
| share of payments Medium or higher | 9.4% | 10.7% (guide's rule alone: 76.2%) |
| end-to-end check: API features vs offline | 0 mismatches of 62,140 | 0 mismatches of 139,376 |
| API score vs offline model | identical | identical |
| server latency per check, p50 / p95 (with the GraphSAGE fusion, in-memory stores) | 16.0 / 24.9 ms | 18.7 / 32.8 ms |
| same check on real MongoDB 7.0 + Redis 7.4 (Docker, 11 Dec 2026) | not run | 12.8 / 22.8 ms |

Reports: `docs/results_precheck.md`, `docs/results_precheck_check.md` (and the same in `docs/v3/`); real servers:
`docs/v3/results_precheck_check_real.md`.
Checking before the SMS exists costs little: 0.019 PR-AUC on v2, 0.025 on v3.

The backend serves v3 by default (`backend/main.py`); `$env:UPI_CONFIG="config.yaml"` before `uvicorn` serves v2.

## Open points
- **Medium band on v3 (decided).** The guide's rule alone (Medium = recall >= 0.9) put about 70% of v3 payments
  in Medium, because 2% label noise makes 90% recall expensive; users would learn to ignore it. The rule now has an
  alert budget: Medium never flags more than 10% of validation payments (`risk.alert_budget`, set to `null` for
  the plain guide rule). Both versions are reported in `results_precheck.md`. On v2 the budget does not bind.
- **Dates in the demo.** The dataset ends on 29 June 2026; a check made "now" sees a gap of months since the
  user's last payment. Use `timestamp` to replay inside the data period.
- Live GraphSAGE score (Pareekshit's `ml/graph/live_score.py`) is not fused in yet.
