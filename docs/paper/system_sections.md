# Draft paper sections: system, latency and load, explainability

Draft by Aditi, 10 Dec 2026. Every number is taken from a result file in the repo; the file is named after each
paragraph so it can be checked. Dataset v3 (`config_v3.yaml`) unless marked v2. Model numbers are the 5-seed,
tuned re-run of 10 Dec 2026; if the team keeps the earlier 3-seed numbers in the paper, change them together.

---

## A. System architecture

The prototype has been built as three parts that share one scoring service: a FastAPI backend, a React dashboard
for analysts, and a native Android app for the payer. Every check passes through the same pipeline and returns the
same risk card, so the phone and the dashboard always show the same score, reasons and advice.

Three kinds of check are served. A pre-payment check (`POST /api/precheck`) scores a payment before the UPI PIN is
entered, from the payee, amount, channel (QR code, payment link, collect request or typed) and the payer's live
history. A text check (`POST /api/analyze-sms`) scores any bank or UPI SMS. A full-context check replays a stored
transaction with all 37 features and the graph evidence around the payee, for the analyst.

For a pre-payment check, the payer's history and graph features were read from a Redis feature store that is
updated after every payment. The same feature code runs offline and online, and a parity test found 0 mismatches
in 450,000 feature values on v3 (`docs/v3/results_feature_parity.md`). A calibrated XGBoost model then gives the
risk score, which was turned into Low, Medium or High with two thresholds chosen on the validation days. High
marks the score where validation precision reaches 0.8. Medium keeps recall at 0.9 but is capped so that at most
10% of payments raise an alert (`ml/risk.py`). Without this cap, 76% of v3 test payments would have been Medium or
higher; with it, 10.7% were, at a recall of 0.720 (`docs/v3/results_precheck.md`).

The score is then explained with TreeSHAP, the fraud type is named (C1 to C9), and advice for that type and stage
is attached in English and Hindi. Each check and the user's later action are stored for review and retraining,
and Medium or High checks are pushed to the dashboard's live alert page over a WebSocket.

**Suggested figure.** Pipeline: phone app or dashboard → FastAPI → feature store → calibrated XGBoost → TreeSHAP →
fraud-type categoriser → playbook → storage and live alerts. There is no architecture drawing in `docs/images/`
yet; one has to be drawn (Python-generated, like the other figures).

---

## B. Latency and load

Source: `docs/results_latency.md` (Experiment G, run on 10 Dec 2026) and `docs/results_load.md` (Locust). Laptop:
Intel 4-CPU, Windows 11, Python 3.12, in-memory MongoDB and Redis substitutes, load generator on the same machine.

The guide sets a target of p95 below 200 ms for one check. Measured one at a time over 300 test-period requests,
the sum of the pipeline stages had a p95 of 12.0 ms for the pre-payment check, 9.2 ms for a pasted SMS and 16.1 ms
for a full-context replay without GraphSAGE edge importance. The live feature store has added only 2.1 ms at p95
(read before the payment and write after it), and the storage write has been the largest single stage of the
pre-payment check at 5.8 ms. Over HTTP with one user, the p95 was 32 ms.

GraphSAGE edge importance has been the one costly step. With it switched on, building the graph evidence took
263 ms at p95 instead of 1.7 ms, and a full-context check over HTTP missed the target even for one user (p95
302 ms). Edge importance is therefore kept off the pre-payment path.

Under a random arrival rate, one server process kept the p95 at 87 ms for 10 checks per second and rose to 244 ms
at 20 checks per second; no check took longer than the app's 1.5 s fail-open limit at these rates.

A Locust test then simulated phone users who each sent a check every one to two seconds, 80% of them
pre-payment checks for real test-period payments and 20% SMS checks. With 10 users (about 7 checks per second),
one server process answered with a p95 of 35 ms and no errors. With 50 users it still kept up at 31 checks per
second, but the p95 rose to 390 ms. At 100 users one process saturated at 32.7 checks per second, and 38.3% of
checks would have hit the app's 1.5 s limit and failed open. Four worker processes served 63.3 checks per second
at 100 users with a p95 of 200 ms, although the four-worker figures varied between runs on the 4-CPU laptop.

**Table suggestion.** Stage p50 / p95 for text-only, pre-payment and full context, from section 1 of
`docs/results_latency.md`. **Figure:** `docs/images/load_test.png`.

---

## C. Explainability

### C1. SHAP reasons
Each risk card has shown the features that pushed the score up, written as plain sentences ("7.8x your usual
amount", "First payment to this person"). TreeSHAP has been exact for the tree models: base value plus SHAP values
matched the model output to within 8.6e-6 log-odds on every check tested (v2, `docs/results_shap_stability.md`).
The reasons were also stable. Across five retrained seeds, the top-three reasons of the full model overlapped with
a Jaccard index of 0.863, and when amounts were changed by ±5% the risk band changed on only 1.08% of flagged
checks. The text-only model was less stable, with a 10.88% band change under the same perturbation, which is one
reason the pre-payment model does not rely on SMS text.

### C2. Fraud-type categoriser
A flagged check is labelled with one of nine fraud types by a three-step rule. Hand-written rules decide first,
then a classifier trained on fraud rows, and finally the SHAP reasons if neither is confident
(`docs/v3/results_categorizer.md`). Rules alone fired on only 27-33% of fraud rows. With full context, the combined
categoriser reached a macro-F1 of 0.938 over the nine types, against 0.612 from SMS text alone. The pre-payment
classifier reached 0.920 on its own (`docs/v3/results_precheck.md`).

### C3. Advice playbook
The playbook (`backend/playbooks/playbook_v1.json`) holds advice for each fraud type and for both stages: before
payment, how to avoid the loss, and after payment, how to recover it. After payment, the common recovery steps come
first (call 1930, report at cybercrime.gov.in, contact the bank). All advice is given in English and Hindi.

### C4. Graph evidence
For the analyst, the payee's neighbourhood is shown as an evidence graph. Indexing the payment events has reduced
building it from 45.6 ms to 1.08 ms per check on v3, with identical output (`docs/results_graph_speed.md`). Edge
importance from GraphSAGE gradients has pointed to the true mule-ring accounts more often than chance. On 21 v3
test transactions, 60.3% of its top three accounts were true ring members against 34.2% for a random pick, and
100% for money-forwarding mules but only 17% for collector rings (`docs/v3/results_experiment_f.csv`, model of
27 Oct 2026).

### C5. Android flow
The phone app (`docs/android_app.md`) has run the same check at the moment of payment. A tapped `upi://pay` link or
a scanned UPI QR code opens a check screen that calls the pre-payment API and shows the level, score, fraud type,
three reasons and advice before the user decides to cancel, pay anyway or report the payee. Bank SMS and
collect-request notifications are checked in the background and raise a warning when Medium or High. If no answer
has arrived within 1.5 s, the app fails open with "Couldn't verify this payment" and lets the payment continue.
Each user action is sent back and stored with the check.

On the emulator (Pixel 7a, Android 16), a link to a mule account was scored High at 0.96 and named Mule network
(C8), and an everyday payment was scored Low at 0.02. A phishing SMS raised a High warning as Phishing / KYC (C3)
within seconds, and stopping the backend gave the fail-open message (results by Ritesh, `docs/android_app.md`).
A test on a real phone is still open.

**Figures:** `docs/images/app_high_link.png` (check screen, High), `docs/images/app_qr_hindi.png` (advice in
Hindi), `docs/images/app_fail_open.png` (fail open), `docs/images/demo_full_context.png` (dashboard risk card).

---

## D. Limitations to state

- The text-only model generalises poorly to SMS from another generator. On the 2,500 seed records it reached a
  PR-AUC of 0.654 and flagged 75.4% of legitimate messages as Medium or higher (`docs/v3/results_seed2500.md`).
- All latency figures come from one 4-CPU laptop with in-memory substitutes for MongoDB and Redis; a real
  deployment adds a network round trip per feature read, feature write and storage write.
- The Android app has been tested on the emulator only.
