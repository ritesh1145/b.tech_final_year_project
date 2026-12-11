# Draft paper sections: data, features, models, risk bands

Draft by Ritesh, 11 Dec 2026. Every number is copied from a result file in the repo, named after each paragraph or
table. Model numbers are the 5-seed (42-46), tuned re-run of 10 Dec 2026, time-based split, mean ± std; the
v3 dataset (`config_v3.yaml`) is the main one, v2 (`config.yaml`) is the easier first version. The agreed number
set is in `docs/project_status.md` section 4.3.

---

## A. Datasets

No public dataset has UPI payments together with their SMS, the payee VPA, the device and the payer's history, so
two synthetic datasets were generated (`ml/generate_v2.py`, `ml/generate_v3.py`).

- **v2**: 15,000 transactions over 90 days. Train days 0-59 (10,034 rows, 10.6% fraud), validation 60-74 (2,547),
  test 75-89 (2,419, 9.0% fraud) (`docs/results.md`).
- **v3**: 30,000 transactions over 180 days from about 1,000 users. Train days 0-119 (20,077 rows, 7.5% fraud),
  validation 120-149 (4,925), test 150-179 (4,998, 7.5% fraud) (`docs/v3/results.md`). v3 adds a payee account
  for every user (so money can be forwarded through mule accounts), payment channels (QR, link, collect,
  typed), nine fraud types (C1-C9) with harder, structure-poor scenarios such as QR swap and investment scams,
  legitimate look-alikes (new merchants, family fan-out, refunds), and about 2% label noise (flipped labels, kept
  in a separate file and never used as a feature) (`ml/generate_v3.py`).

**Is the data too easy?** On the v3 test days every single rule stays below F1 0.5: the best, "sender is not a
registered bank header", reaches 0.222 and "first payment to this payee" 0.221, against 0.63-0.76 for the models
(`docs/v3/results_evaluation.md`, section 1).

## B. Features

37 features in three groups, all computed only from data before the transaction (`ml/features/`):

- **A, transaction and SMS (22)**: amount, log amount, hour, day of week, night flag, SMS length, link or phone
  number, urgency score, PIN / request / refund words, missing payee, scam word in the payee name, sender header
  type (registered bank, numeric, other) and the UPI app (6 one-hot).
- **B, user history (6)**: amount vs the user's mean and maximum, hours since the last payment, payments in the
  last 24 h, distinct payees so far, deviation from the user's usual hour.
- **C, graph (9)**: distinct payers of the payee (all time and 24 h), payments to the payee in the last hour,
  payee never seen before, users on the same device, first payment from this user to this payee, the user's
  payments in the last 10 minutes, the user's history length, and payments sent out by the payee's account in the
  last 24 h (forwarding).

The **pre-payment (precheck) model** uses only what is known before paying: the 31 features of
`docs/v3/results_precheck.md` (A without the SMS features, plus the payment channel; all of B and C). At check
time B and C come from a Redis feature store that is updated after each payment. Replaying all 30,000 v3
transactions gave 0 mismatches in 450,000 values against the offline training table, both with the in-memory
store and with a real Redis server (`docs/v3/results_feature_parity.md`, `docs/v3/results_feature_parity_real.md`).

## C. Time-based split

Train, validation and test are consecutive periods. Every threshold, fusion weight and calibration is fitted on
the validation days and frozen for the test days, which matches deployment: a model is always tested on later
payments than it was trained on. A random stratified split of v3 gives PR-AUC 0.732 ± 0.020 for A+B+C against
0.753 ± 0.001 for the time split, i.e. slightly lower and twenty times more variable across seeds, because
the same fraud event is spread over train and test (`docs/v3/results_evaluation.md`, section 2).

## D. Models, calibration and risk bands

**Classifiers.** Logistic regression, random forest, XGBoost and LightGBM on A+B+C, with class weighting by the
legit/fraud ratio of the training days. XGBoost settings were tuned on validation PR-AUC (`ml/tune_xgb.py`, 30
random settings plus the current one, seeds 42-44); a setting replaces the current one only if it is better by
more than one standard deviation across seeds. For the v3 full model this chose 200 trees of depth 8 (validation
PR-AUC 0.7189 → 0.7364; `docs/v3/results_tuning.md`).

**Calibration and bands.** The precheck score is calibrated with isotonic regression on the validation days and
cut into Low / Medium / High by one shared rule (`ml/risk.py`): High where validation precision reaches 0.8; Medium
where validation recall is still at least 0.9, but capped so that at most 10% of validation payments are Medium or
higher (the alert budget). On v3 the recall rule alone would put Medium at 0.021 and flag 76.2% of test payments;
with the budget Medium is 0.073 and 10.7% are flagged, at a recall of 0.720 (`docs/v3/results_precheck.md`).

**Table I. Model comparison, test period, PR-AUC (mean ± std, 5 seeds)**

| Model (features A+B+C unless stated) | v2 | v3 | v3 F1 |
|---|---|---|---|
| Logistic regression | 0.956 ± 0.000 | 0.671 ± 0.000 | 0.653 |
| Random forest | 0.988 ± 0.001 | 0.744 ± 0.002 | 0.766 |
| LightGBM | 0.994 ± 0.000 | 0.738 ± 0.003 | 0.759 |
| XGBoost | 0.993 ± 0.000 | 0.753 ± 0.001 | 0.759 |
| XGBoost + GraphSAGE fusion | 0.993 ± 0.000 | **0.763 ± 0.001** | **0.777** |
| Precheck XGBoost (before the SMS, calibrated) | 0.973 ± 0.004 | 0.713 ± 0.005 | 0.712 (at High) |

Sources: `docs/results.md`, `docs/v3/results.md`, `results_fusion.md`, `results_precheck.md` (v2 and v3).

## E. Ablation: what each feature group adds

**Table II. XGBoost ablation, test PR-AUC** (`docs/results.md`, `docs/v3/results.md`, section 2)

| Features | v2 | v3 |
|---|---|---|
| A (SMS and transaction only) | 0.928 ± 0.001 | 0.636 ± 0.001 |
| A+B (+ user history) | 0.975 ± 0.000 | 0.702 ± 0.001 |
| A+B+C (+ graph) | 0.993 ± 0.000 | 0.753 ± 0.001 |

History adds 0.047 (v2) / 0.066 (v3) and the graph features another 0.018 / 0.051. On v3, class weighting costs a
little PR-AUC (no weighting 0.761 ± 0.001, SMOTE 0.722 ± 0.004) but is kept for its higher recall at the chosen
threshold (0.668 vs 0.656; `docs/v3/results.md`, section 3).

## F. GraphSAGE fusion

The GraphSAGE score (model and training: `graph_sections.md`) is fused with XGBoost as s = w·p_XGB + (1 − w)·p_GNN,
w chosen on validation. On v3 it adds 0.010 PR-AUC to the full model (0.753 → 0.763, w = 0.80) and 0.051 when the
hand-crafted graph features are absent (A+B 0.702 → 0.753); on v2 validation picks w = 1, so it adds nothing
(`results_fusion.md`). In the live API the fused pre-payment score is calibrated and banded with the same rule;
the deployed v3 model goes from 0.706 to 0.722 PR-AUC (5-seed mean 0.722 ± 0.005; `docs/v3/results_live_graph.md`).

## G. Pre-payment check vs full context

The precheck model cannot see the SMS, because it runs before the payment exists. On the same v3 test payments
(seed 42) it reaches PR-AUC 0.713 against 0.738 for the full A+B+C model (v2: 0.973 vs 0.992;
`results_precheck.md`). At High it catches 66.6% of fraud at precision 0.766 (v3), before any money has moved.

## H. Limitations to state

- All data is synthetic from our own generators; every number drops from v2 to v3, and v3 is the honest one.
- The SMS-only model does not carry over to SMS from another generator: on 2,500 older seed records (34.9% fraud)
  it reached PR-AUC 0.654 and flagged 75.4% of legitimate messages Medium or higher
  (`docs/v3/results_seed2500.md`). The pre-payment model does not depend on SMS text.
- v3 includes about 2% flipped labels, which caps every model below a perfect score.
