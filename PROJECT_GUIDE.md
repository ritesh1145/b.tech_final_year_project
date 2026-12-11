# PayShield: Complete Project Guide

**Explainable Temporal-Graph-Based UPI Fraud Detection with Real-Time Pre-Payment Risk Advisory**
B.Tech CSE final-year project, Sharda School of Computing Science & Engineering, Sharda University, Greater Noida.

| | |
|---|---|
| Team | Pareekshit Singh, Aditi Yadav, Ritesh Singh |
| Guide | Dr. Swati Singal |
| Co-guide | Dr. Shelja Sharma |
| Main repo | `ritesh1145/b.tech_final_year_project` (each member works on `main` of their own fork and opens a PR) |
| Paper | "Explainable Graph-Based UPI Fraud Detection and Risk Advisory", IEEE two-column, 6 pages, for INDIACom-2027 |
| Status (11 Dec 2026) | system built end to end (with accounts, sign-in and a MongoDB database), all experiments run over 5 seeds, paper written; a few real-phone rows still open |

This file holds everything about the project in one place: what it is, why, how every part works, every
experiment and number, how to run and demo it, the history of the work, the known problems and what is left.
Every number below comes from a result file in `docs/` and a script in the repo. Nothing was estimated by hand.
For the shorter run guide see the [README](README.md); for the per-phase status table see
[`docs/project_status.md`](docs/project_status.md).

---

## 0. Read this first: the whole project on one page

This section is written so that a reader who knows nothing about the project (a teacher, an examiner, a new team
member or an AI assistant) gets the full picture. The numbered sections after it give the details.

**What PayShield is.** A system that warns a UPI user that a payment looks like fraud **before** they enter their
UPI PIN, explains why in plain English or Hindi, names the kind of scam and says what to do. It only advises: it
never moves money, never sees the PIN and never blocks a payment.

**Why it is needed.** Most UPI fraud is not hacking. The real user is tricked (fake "enter PIN to receive money"
requests, fake KYC SMS, swapped shop QR codes, fake investment schemes) and approves the payment. The money then
passes through "mule" accounts. Since the payment is genuine from the bank's point of view, the only useful moment
to warn is just before the PIN.

**How it decides.** Each check combines three kinds of information:
1. the payment itself (amount, time, payee name, how it was started: QR, link, collect request, typed);
2. the user's own past behaviour (is this amount or this payee unusual for them?);
3. the network around the payee (how many different people paid this account recently, does it forward the money
   at once, is one phone used by many accounts?).

An **XGBoost** model (gradient-boosted decision trees) scores these features. A **GraphSAGE** model (a graph neural
network) scores the network of users, payee accounts and devices. The two scores are averaged with a fixed weight
(70/30 for pre-payment checks). The result is mapped to **Low / Medium / High** risk. **SHAP** turns the score into
the top reasons ("6 different people paid this payee in 24 h"), a set of rules and a classifier name the fraud
type (C1-C9, section 5.4) and a playbook gives advice for that type.

**One check, end to end (real output, 11 Dec 2026).** Demo user U0120 is about to pay Rs 48,000 through a payment
link to `rahul.9131@ybl`, an account they never paid before. The phone app (or dashboard form) sends this to
`POST /api/precheck`. The answer (model `xgb-precheck-v2+graphsage`, XGBoost fused with GraphSAGE) is **High, 86%**,
fraud type **C8 Mule network** (second guess C6 Account takeover). The top reasons from SHAP are "Amount Rs 48,000",
"Unusual time for you (12.7 h from your usual hour)" and "Nobody has paid this payee before". The advice explains
the mule pattern, and the buttons are *Cancel payment* and *Report this UPI ID*, with the same advice in Hindi.
Typical time for such a check is under 10 ms at the API (p95 9.4 ms, section 13). The check is stored in MongoDB
with the user's account and appears on the analysts' Live alerts page.

**The parts.**
| Part | Technology | Role |
|---|---|---|
| Data | Python simulator (`ml/generate_v3.py`) | 30,000 synthetic UPI payments of 1,000 users over 180 days with nine fraud types (no public UPI dataset has SMS, history and a network together) |
| Models | XGBoost, PyTorch Geometric (GraphSAGE), SHAP | scoring, graph scoring, explanations; an extra XGBoost model judges SMS text (SMS checker v2) |
| Backend | FastAPI (Python 3.12) | API for checks, history, accounts; serves the dashboard; port 8000 |
| Live features | Redis (or in-memory fakeredis) | keeps each user's and payee's running history so a check uses exactly the features the model was trained on |
| Database | MongoDB 9.0 (Windows service on the laptop) | accounts, every check with its explanation, feedback; raw SMS deleted after 7 days |
| Dashboard | React + Vite | sign in, analyse a payment or SMS, live alerts, history, review queue, graph view, trends, accounts |
| Phone app | Android, Kotlin | checks UPI QR codes and payment links before the payment app opens; checks bank SMS and collect requests in the background |
| Paper | IEEE two-column, 6 pages | for INDIACom-2027 (`docs/paper/`) |

**Main results** (main dataset v3, time-ordered split: trained on days 0-119, tested on the unseen days 150-179,
mean of 5 random seeds; details in section 12).
| Question | Answer |
|---|---|
| Does user history help? | PR-AUC 0.636 (payment and SMS only) → 0.702 (+history) |
| Do graph features help? | → 0.753 (+graph features) |
| Does GraphSAGE add more? | → **0.763** fused (F1 0.777) |
| How good is the check before paying (no SMS yet)? | PR-AUC **0.722** fused; at High: recall 0.666, precision 0.766 |
| Is it fast enough? | pre-payment API p95 **9.4 ms** (target < 200 ms) |
| Does the live system compute the same features as training? | **0 mismatches** in 450,000 feature comparisons |
| Do the graph explanations point at the real mule ring? | precision@3 **0.683** vs 0.342 for random edges |
| Does the SMS checker leave genuine SMS alone? | SMS checker v2 flags **2.9%** of safe SMS from another generator (old model 66.6%) |

PR-AUC (area under the precision-recall curve) is the main metric because fraud is rare (about 7.5% of test
payments). Lower numbers on v3 than on v2 are expected: v3 was made deliberately harder (hard negatives, 2% wrong
labels, mule accounts with ordinary names), and the best single hand-written rule scores F1 only 0.222 on it.

**What is real and what is not.** The payments and SMS are simulated, so the scores are not production estimates;
the claim is the relative gain from history, graph features and GraphSAGE. The software is real and was tested end
to end: the app on a real phone (OPPO A78, Android 15), the database and Redis on real servers, load with up to 100
simulated phones. The SMS checker has so far been tested only on generated messages.

**Current state (11 Dec 2026).** Everything is built and documented; all experiments are run over 5 seeds; the
paper is written (6 pages). The system runs on the laptop; phones connect over the same Wi-Fi (online hosting was
tried and dropped, section 25). Open items are in section 21: test the sign-in APK on a phone, test the SMS checker
on real labelled SMS, confirm authorship with the guide before submitting.

**How to read the rest.** Sections 1-3: idea and team. 4: history of the work. 5-8: data, features, models,
explanations. 9-11: the software. 12-14: every experiment and number. 15-18: run, rebuild, demo, configure.
19-21: paper, limitations, open items. 22: viva questions. 23: glossary of every technical term. 24-25: the latest
work and the hosting decision.

**Conventions.** Every number comes from a result file in `docs/` produced by a script in the repo; nothing was
estimated by hand. "v3" is the main dataset (`config_v3.yaml`), and the backend uses it by default. Dates are in
2026. "Medium+" means Medium or High. "Seed" means one full run with a different random start; results are the mean
of seeds 42-46. File paths are relative to the repository root.

---

## Contents
0. Read this first: the whole project on one page
1. The problem and the idea
2. Research question, objectives and contributions
3. Team, roles and guides
4. Timeline of the work (from the first commit to today)
5. Datasets (v1, v2, v3, seed_2500, parser sets)
6. Features (groups A, B, C) and how leakage was avoided
7. Models (XGBoost modes, baselines, GraphSAGE, fusion, calibration, risk bands)
8. Explanations, fraud types and advice
9. System architecture: backend, feature store, accounts and sign-in, storage and privacy
10. Dashboard (React)
11. Android app (Kotlin)
12. Experiments A to I and all results
13. Latency and load tests
14. Checks that prove the live system equals the offline one
15. How to run, rebuild and demo
16. Repository map
17. Configuration and environment switches
18. Git workflow and team rules
19. The research paper
20. Known issues and limitations
21. What is still open
22. Viva preparation: likely questions and answers
23. Glossary
24. Latest work in one place (11 Dec 2026): what was added, how to use it, what is left
25. Running it online: what was tried and why it was not deployed

---

## 1. The problem and the idea

UPI (Unified Payments Interface) is India's main retail payment system. Most UPI fraud is **authorised
push-payment fraud**: the real user is tricked into approving the payment themselves. Typical tricks:

- a fake **collect request** ("enter your PIN to receive money");
- an SMS about a **blocked account or KYC update** with a link or phone number;
- a call from a fake **bank officer** or police;
- a **swapped QR code** at a shop;
- a fake **investment** that pays small returns first;
- a fake **payment proof** ("I sent too much, please return the extra").

The money then moves through **mule accounts** (accounts that collect and forward stolen money). Because the
user approves the payment and it settles in seconds, there is no stolen password to detect. A warning is only
useful **before the PIN is entered**.

Existing student and published UPI work mostly scored a transaction **after** it happened, on random splits of
Kaggle or card data, reported 95-99% accuracy and gave no reason for the score.

**Our idea (PayShield):** check a payment at the moment of decision and

1. score the risk from the payment, the user's own history and the network of accounts around the payee;
2. explain the score in plain words (SHAP reasons) and show the suspicious accounts (graph evidence);
3. name the fraud type (C1-C9);
4. give advice that fits the type and the stage (before or after payment) in English and Hindi;
5. store every check and the user's feedback for later retraining.

The system only **advises**. It never touches money, PINs or bank systems, and it can never block a payment
(the phone app "fails open" after 1.5 s).

---

## 2. Research question, objectives and contributions

**Research question.** Can a hybrid of transaction-level machine learning and temporal graph learning detect and
explain UPI fraud **before the payment**, within a real-time budget (p95 < 200 ms)?

**Objectives**
1. Build a realistic synthetic UPI dataset with SMS text, user behaviour over time and an account/device network.
2. Compute leakage-free features from the SMS, the user's history and the graph.
3. Compare models under a strict time-ordered split over several seeds.
4. Add a GraphSAGE network and fuse it with XGBoost.
5. Explain every score, name the fraud type and give advice.
6. Serve it in real time (API, feature store, storage) with a dashboard and an Android app.
7. Measure latency, load, explanation quality and parity between the live and offline systems.

**Contributions (as written in the paper)**
1. A pre-payment advisory scoring QR, link, collect-request and typed payments before the PIN, served from a live
   feature store that matches the offline training features exactly.
2. A leakage-free hybrid detector fusing XGBoost (transaction + history + graph features) with GraphSAGE trained on
   daily graph snapshots, with an ablation of each information source.
3. Explanations through TreeSHAP sentences, an evidence subgraph, edge saliency, nine fraud types and bilingual
   stage-aware advice, with measured stability and edge-importance precision.
4. A behavioural UPI simulator with connected fraud events, hard negatives and label noise, plus a load-tested
   service and an Android client.

---

## 3. Team, roles and guides

| Member | Main areas |
|---|---|
| **Ritesh Singh** | repo owner (upstream), EDA, feature groups A/B/C, baselines, tuned XGBoost, live Redis feature store, pre-payment check (`/api/precheck`), fraud-type categoriser and playbook, MongoDB storage and feedback, evaluation checks, seed_2500 test set, final 5-seed re-run, real MongoDB/Redis runs, **Android app** and real-phone test |
| **Aditi Yadav** | FastAPI backend, SHAP explanations in API and UI, React dashboard (6 pages), SMS parser (v1-v3) and its accuracy tests, Experiment G latency, Locust load test, SHAP stability, Hindi advice review, README, paper formatting |
| **Pareekshit Singh** | first dataset, graph features and graph schema, scenario analysis, GraphSAGE, hybrid fusion, graph evidence (indexed), dataset v3, edge importance, embedding cache, live GraphSAGE score in the API, drift and retraining loop (Experiment H), precision@k (Experiment E), Experiment F, explanation quality, blind parser set, graph sections and figures of the paper |

Guide: **Dr. Swati Singal**. Co-guide: **Dr. Shelja Sharma**. Both are listed as authors 4 and 5 on the paper;
confirm with the guide before submission.

---

## 4. Timeline of the work

70 commits from 22 Sep 2026 to 11 Dec 2026. Pull requests #1-#21 went into `ritesh1145/b.tech_final_year_project`.

| Date | Who | What happened |
|---|---|---|
| 22 Sep 2026 | all | repo created (README, initial commit), first dataset (PR #1, #2) |
| 3 Oct | Aditi, Pareekshit | repo skeleton, `.gitignore`, requirements, v1 dataset moved (PR #3); **v2 temporal, graph-aware generator and 15k dataset** (PR #4); graph feature script and graph schema doc (PR #5) |
| 5 Oct | Pareekshit, Aditi, Ritesh | scenario feature analysis and example graph (PR #6); **FastAPI skeleton and React SMS analyser** (PR #7); EDA, feature groups A/B/C, time-based baselines, data dictionary, issues log, trained XGBoost |
| 6 Oct | Aditi | XGBoost models + **SHAP explanations** in API and UI (PR #8) |
| 7 Oct | Pareekshit, Aditi | **GraphSAGE, hybrid fusion ablation, graph evidence** (PR #9); graph evidence in API and UI (PR #10) |
| 17 Oct | Ritesh | **fraud-type categoriser C1-C9 and advice playbook**; evaluation checks (too-easy test, random vs time split, PR curves, confusion matrices) |
| 22 Oct | Ritesh, Aditi, Pareekshit | **MongoDB storage, feedback, payee reports, reputation**; history filters, `/ws/alerts`, `/api/trends`, `/api/models`, **dashboard routing and pages** (PR #11); **dataset v3 generator** and `config.yaml` time split |
| 27 Oct | Aditi, Pareekshit | parser accuracy eval, **latency test (Experiment G)**, SHAP stability, parser v2, 3-4x faster scoring (PR #12); **v3 results, edge importance, embedding cache, live GraphSAGE score, Experiment F, indexed graph evidence (~35x faster)** (PR #13, #14) |
| 30 Oct - 1 Nov | Ritesh, Aditi | **live Redis feature store + parity test (0 mismatches)**; **`POST /api/precheck`** with calibrated precheck model and end-to-end check; README run guide and project status (PR #15) |
| 10 Dec | Ritesh | **Android pre-payment app**, seed_2500 test set, **5-seed v3 results** |
| 10 Dec | Pareekshit | **live GraphSAGE fusion in precheck/analyze-txn**, drift + retraining loop (Experiment H), precision@k (Experiment E), blind parser set (PR #16) |
| 10 Dec | Aditi | Experiment G re-run with precheck and edge importance, **Locust load test**, Hindi advice review (PR #17); **parser v3**, latency and Locust re-run with live fusion (PR #18) |
| 11 Dec | Pareekshit | edge importance on request, test-period embedding cache for replays, Experiment F over 5 seeds, explanation quality, paper figures (PR #19); memory-growth fix in edge importance, final graph docs (PR #21) |
| 11 Dec | Aditi | latency and Locust re-run with edge importance on request and full replay cache (PR #20) |
| 11 Dec | Ritesh | Android fixes and **real-phone test (OPPO A78, Android 15)**, **real MongoDB/Redis runs**, agreed numbers, paper draft (b275068) |
| 11 Dec | Aditi (for the team) | blind2 parser evaluation, 3 Hindi fixes, references with DOIs, AI-use disclosure, demo rehearsal, **6-page IEEE paper**, this guide |
| 11 Dec | Aditi | dashboard restyle (muted navy, PayShield brand); **backend serves the built dashboard**, phone layout, **dashboard inside the Android app**; APK built with a portable JDK 17 |
| 11 Dec | Aditi | **accounts and sign-in** (Argon2id, revocable tokens, roles user / analyst / admin, lockout, delete account), every check linked to its account, **MongoDB 9.0 installed on the laptop as a Windows service**, sign-in, account and users pages, sign-in screen in the app |
| 11 Dec | Aditi | **SMS checker v2**: realistic bank / scam SMS corpus, message-level labels, new features, safe-message rule; deployed in `/api/analyze-sms` |
| 11 Dec | Ritesh | delete-my-data clears the feature store; payments recorded only when the user pays (`defer_record`) |
| 11 Dec | Aditi | online hosting tried (Hugging Face Space, Render) and dropped; see section 25 |

**Phases (guide's 10-phase plan):** 0 setup, 1 dataset, 2 baselines, 3 features + Redis, 4 XGBoost + SHAP + API,
5 fraud types + advice, 6 storage + feedback, 7 dashboard + Android, 8 GraphSAGE + fusion, 9 retraining loop,
10 experiments + paper. **All ten are done**; only some real-phone rows of phase 7 remain.

---

## 5. Datasets

No public dataset links UPI SMS text, user behaviour over time and a network of people and devices. So we built a
**behavioural simulator** that models people over time, not independent rows: each user has a home device, regular
payees, a usual spending range and usual hours. Fraud is injected as **connected events** (several victims paying
the same mule, several accounts on one device, a small test debit then a drain).

### 5.1 v1 (`ml/generate_v1.py`, `docs/dataset_v1_readme.md`)
First attempt. No user, device or full timestamp and a 35% fraud rate. **Unusable for graph and time work**, so
it was replaced. Its 2,500 seed records were later reused as an independent test set (seed_2500).

### 5.2 v2 (`ml/generate_v2.py`, `config.yaml`)
15,000 transactions, 400 users, 90 days, **10.1% fraud**, 6 patterns.
Split by days: train 0-59, validation 60-74, **test 75-89 (2,419 rows, 9.0% fraud)**.
Problem: the single rule "payee name contains a scam word" reached F1 0.605, i.e. the data was too easy.

### 5.3 v3 (`ml/generate_v3.py`, `config_v3.yaml`) — the main dataset for the paper and demo
30,000 transactions, 1,000 users, 180 days, all **nine fraud types**, 19 mule rings (with seed 42) of 3-6 accounts
active 8-20 days whose collectors forward 85-98% of the money to 1-2 ring accounts within minutes.
**Hard negatives:** refunds, salary credits, family fan-out, genuine collect requests, shops paid through personal
UPI ids, genuine payees with scary names (e.g. `nsdl.kyc@sbi`).
**Label noise:** 2% of labels flipped (600 rows, ids in `data/raw/upi_v3_noise_ids.csv`). Stored fraud rate
**7.4%** (5.6% true fraud + noise).
Split: train 0-119, validation 120-149, **test 150-179 (4,998 rows, 7.5% fraud; 96 test labels flipped)**.
Difficulty checks: only ~5% of mule accounts have scam-like names; best single rule ("sender is not a bank
header") F1 **0.222**; a payee blacklist from training-period fraud has precision **0.034** on the test period.

Each row: `txn_id`, timestamp, payer user id, payer and payee VPA, device id, amount, sender header, UPI app,
channel, SMS text, `is_fraud`, `fraud_scenario`, `scenario_id` (all victims and hops of one ring share `RING..`).
Full field list: [`docs/data_dictionary.md`](docs/data_dictionary.md); problems found: [`docs/dataset_issues.md`](docs/dataset_issues.md).

### 5.4 Fraud types (taxonomy, `ml/categorize/taxonomy.py`)
| Type | Name | Simulated behaviour |
|---|---|---|
| C1 | Collect-request scam | "Enter PIN to receive" request from a mule |
| C2 | Fake payment proof | fake credit SMS, then "return the extra" |
| C3 | Phishing / KYC | blocked-account SMS with a link or number |
| C4 | Impersonation (stealth) | one ordinary-looking payment to a mule |
| C5 | QR swap | shop customers pay a personal UPI id |
| C6 | Account takeover | burst of debits, or one device used by many accounts |
| C7 | Investment scam | small credits back, then growing payments |
| C8 | Mule network | fan-in to a collector that forwards the money |
| C9 | High-value anomaly | small probe debit, then a large drain |

Simulator scenario names (used in the recall figure): Mule Fan-In, Mule Ring, Mule Forwarding, Phishing,
Shared-Device Ring, Rapid Burst, Probe Then Drain, Fake Payment Proof, Investment Scam, QR Swap, Stealth Fraud.

### 5.5 Other data
| File | What |
|---|---|
| `data/eval/seed_2500.csv` | 2,500 v1 seed records turned into SMS by `ml/convert_seed.py` (another generator, never used for training) |
| `data/eval/` parser sets | hand-labelled SMS: holdout set, Pareekshit's blind set, Ritesh's second blind set `sms_parser_blind2.csv` (30 SMS) |
| `config_v3_stream.yaml` | 13-week v3 stream for the retraining experiment |

---

## 6. Features

Computed by **replaying transactions in time order and reading each state before updating it**, so a feature at
time t uses only events before t (no future leakage). Offline: `ml/features/build_features.py`,
`ml/graph/graph_features.py`. Live: `ml/features/live_features.py` (Redis).

| Group | Count | Examples |
|---|---|---|
| **A** SMS / payment | 22 | amount, log amount, hour, night flag, link present, phone number present, urgency level, PIN / request / refund wording, payee name cues, sender-header type, UPI app |
| **B** user history | 6 | amount vs user's mean, amount vs user's max, hours since last payment, payments in 24 h, distinct payees, deviation from usual hour |
| **C** graph | 8 (v2), 9 (v3) | distinct payers of the payee (ever and 24 h), payee's payments in the last hour, new payee, new payer-payee pair, users per device; v3 adds `g_vpa_out_txn_24h` (money forwarded by the payee within 24 h) |

Total 36 (v2) / 37 (v3).

**Feature sets per model**
- Full-context model: A+B+C (all).
- Text-only model: 10 features from a pasted SMS (older model; still used inside fraud-type detection).
- SMS checker v2: 33 features describing the message itself (bank reference, OTP warning, link type, "PIN to
  receive", prize or job wording, sender type), section 12.11. Used by `POST /api/analyze-sms`.
- Pre-payment model: 26 (v2) / 31 (v3) features known before paying (amount, time, app, payee name, channel and the
  live B and C features). No SMS, because the SMS only exists after the payment.

---

## 7. Models

### 7.1 XGBoost (three modes)
| Mode | File | Used by |
|---|---|---|
| full context | `ml/models/v3/xgb_abc.joblib` | `GET /api/analyze-txn/{id}` (replay a test transaction) |
| text only | `xgb_text.joblib` | older SMS model; its features still feed the fraud-type step |
| SMS checker v2 | `xgb_sms_v2.joblib` | `POST /api/analyze-sms` (is the message itself a scam), section 12.11 |
| pre-payment | `xgb_precheck.joblib` | `POST /api/precheck` (phone app and dashboard form) |

**Tuned settings** (chosen on validation PR-AUC by `ml/tune_xgb.py`; a setting was adopted only if its gain beat
one standard deviation across seeds; stored in `config_v3.yaml`):
- full: 200 trees, depth 8, learning rate 0.03, colsample 0.6, min_child_weight 5;
- precheck: 200 trees, depth 6, learning rate 0.05, colsample 0.6, reg_lambda 3;
- class weight = class ratio (`scale_pos_weight`).
The old INDIACom draft said "300 trees, 0.08, depth 5"; that is outdated.

### 7.2 Baselines (`ml/train_baselines.py`)
Logistic regression, random forest, LightGBM on the same features and the same split.

### 7.3 Calibration and risk bands (`ml/risk.py`, config `risk:`)
Precheck scores are calibrated with **isotonic regression** on the validation days.
- **High** = score where validation precision reaches 0.8.
- **Medium** = score where validation recall is 0.9, **capped by a 10% alert budget** (without the cap 76.2% of v3
  payments would be Medium+).
- In the app a High score after payment is shown as **Critical**.

### 7.4 GraphSAGE (`ml/graph/train_graphsage.py`)
- Nodes: users, UPI ids (VPAs), devices. Edges: payments and device use. In v3 a user is also linked to their own
  VPA, so money forwarded by a mule forms a two-hop path.
- **Temporal:** a transaction on day d is scored on the snapshot of edges from earlier days only; labels are never
  in the graph.
- Two SAGEConv layers (PyTorch Geometric), 64 hidden units, edge features; payer, payee and device embeddings are
  concatenated into a two-layer head with dropout 0.2. Adam, learning rate 0.005, weight decay 1e-5, 40 epochs.
- Tuning (`ml/graph/tune_graphsage.py`): hidden size, layers, neighbours and learning rate on validation; no setting
  beat the current one by more than one std, so it stayed (`docs/v3/results_gnn_tuning.md`).

### 7.5 Fusion (`ml/fusion.py`, `ml/fusion_live.py`)
`s = w · p_XGB + (1 − w) · p_GNN`, with w chosen on the validation days.
Offline full model w = 0.80 (v3), 1.00 (v2). Live: precheck w = 0.7, analyze-txn w = 0.8.
Live serving (`ml/graph/live_score.py`, `backend/services/graph_service.py`): GraphSAGE embeddings for the current
day are computed once and cached, so a check needs only the scoring head; **50 ms budget**, falls back to XGBoost
alone if the graph score is missing or late. The cache also holds every test-period day so dashboard replays are
fused (34.6 MB, prepared in 13.1 s in the background).

### 7.6 Retraining loop and drift (Experiment H; `ml/retrain.py`, `ml/drift.py`)
Feedback labels, rolling window, shadow model, promote only if the validation gain > 1 std and alerts stay within
budget, rollback. Drift via PSI on the score (`GET /api/drift`). On a 13-week stationary v3 stream it showed no
benefit (never 0.662, weekly 0.661, on drift 0.662 PR-AUC; max PSI 0.055; the gate blocked 55 candidates).

---

## 8. Explanations, fraud types and advice

**SHAP reasons.** `shap.TreeExplainer` gives the exact additive contribution of each feature in log-odds. The top
contributions become sentences, e.g. "Different people who paid this payee in 24 h: 6" or "7.8x your usual
amount". Pitfall (shap 0.52): `expected_value` is 0 until `shap_values()` has been called once.

**Graph evidence** (`ml/graph/evidence.py`, `EventIndex`): an evidence subgraph of the payee's earlier payers and
other accounts on the same device. Indexed version gives identical output in ~1 ms instead of 15-45 ms.

**Edge importance** (`ml/graph/edge_importance.py`): gradient saliency on edge masks of the GraphSAGE computation
graph ranks the edges that drove the graph score. Slow, so it is **only computed when an analyst opens the graph
view** (`GET /api/graph-importance/{txn_id}`, LRU cache, runs in one dedicated thread to avoid memory growth).

**Fraud type** (`ml/categorize/`, `backend/services/category_service.py`), for Medium or higher risk:
1. exact rules first (e.g. a collect request asking for a PIN = C1);
2. otherwise an XGBoost multi-class classifier trained on fraud rows, if its top probability ≥ 0.5;
3. otherwise SHAP decides C8 (graph-driven) or C9 (amount-driven).

**Advice** (`backend/playbooks/playbook_v1.json`): per type and stage, English and Hindi. After payment, recovery
steps come first: helpline **1930**, **cybercrime.gov.in**, the bank. Three Hindi phrases were made more natural
on 11 Dec 2026 (a native speaker's read is still welcome).

**Payee reputation:** `r = 1 − 0.15·n_report − 0.35·n_confirmed`, from user reports; shown as a warning, not yet a
model feature.

---

## 9. System architecture

```
Input:       payment intent (QR / link / collect / typed)  |  transaction SMS  |  transaction stream
Processing:  payment data | SMS parser | Redis feature store (live history + graph counters) | temporal graph
Risk:        calibrated XGBoost (precheck / full) + GraphSAGE embeddings -> fusion; SMS checker v2 for SMS text
Explanation: SHAP sentences, evidence subgraph, edge importance, fraud type C1-C9, advice EN/HI
Output:      risk card before the PIN | storage + feedback (hashed ids, 7-day SMS) | dashboard + live alerts
Access:      accounts and sign-in (roles user / analyst / admin) in front of every endpoint
```
Architecture figure: `docs/paper/figures/fig1_architecture.png` (also `docs/images/architecture.png`).

### 9.1 How one check flows
```
input -> features (parser / Redis feature store / features.csv)
      -> XGBoost probability (+ live GraphSAGE, fused) -> calibrated -> Low / Medium / High
      -> SHAP reasons -> graph evidence (full mode) -> fraud type, stage, advice EN/HI
      -> storage (MongoDB or in-memory) -> /ws/alerts pushes Medium+ checks to the dashboard
```

### 9.2 Backend API (`backend/main.py`, FastAPI)
| Method | Path | Does |
|---|---|---|
| GET | `/api/health` | models, config, storage, feature store, graph score, graph importance status |
| POST | `/api/precheck` | check a payment before paying (user, payee VPA, amount, channel, app, device, optional message, optional timestamp) |
| POST | `/api/analyze-sms` | check a pasted or received SMS (SMS checker v2, `xgb-sms-v2`) |
| GET | `/api/samples`, `/api/analyze-txn/{txn_id}` | list and replay test-period transactions (full model + graph evidence) |
| GET | `/api/graph-importance/{txn_id}` | GraphSAGE edge importance on request |
| POST | `/api/feedback`, `/api/report-vpa` | label a check; report a payee |
| GET | `/api/entity/{vpa}/risk`, `/api/graph/{vpa}` | payee reputation; payee network |
| POST | `/api/predictions/{id}/action` | what the user did (cancelled / paid anyway / reported); POST because Android cannot send PATCH |
| GET | `/api/predictions/{id}`, `/api/history`, `/api/history/{id}`, `/api/stats`, `/api/trends`, `/api/models`, `/api/drift` | stored checks and dashboard data |
| DELETE | `/api/users/{id}/data` | delete a dataset user's data (admin) |
| POST | `/api/auth/register`, `/api/auth/login`, `/api/auth/logout` | create account (first = admin), sign in (returns a token), sign out |
| GET / PATCH | `/api/auth/me` | own profile (name, UPI user id, device id); POST also accepted for Android |
| POST / DELETE | `/api/auth/password`, `/api/auth/me` | change password (signs out other devices); delete account and all its checks |
| GET / PATCH | `/api/admin/users`, `/api/admin/users/{id}` | list accounts; change role or disable (admin) |
| WS | `/ws/alerts?token=` | live push of Medium+ checks (analysts and admins) |
| GET | `/` and any other path | the built dashboard (`frontend/dist`), so one port serves API and website |

Who may call what: health and the auth endpoints are open; checks, history, feedback, reports and own predictions
need any account (a user sees only their own checks); replays, samples, graph, stats, trends, models, drift and the
live alerts need analyst or admin; account management needs admin. Every call sends `Authorization: Bearer <token>`.

Services (`backend/services/`): `ml_service.py` (models, SHAP), `precheck_service.py`, `features.py` (feature
store), `sms_parser.py`, `category_service.py`, `graph_service.py`, `storage.py`, `auth.py` (accounts),
`results_service.py`, `scoring.py`.
Response schema: `AnalyzeResponse` in `backend/schemas.py`.

### 9.3 Live feature store (`ml/features/live_features.py`, `docs/feature_store.md`)
Redis keys `feat:*`, indexed by **salted hashes** of user, payee and device ids. Per user: count, mean, max, last
payment time, rolling 24 h windows, sets of distinct payees / payers / device users. Read before and updated after
every check. At startup the API loads the dataset history in the background; until it is ready `/api/precheck`
answers 503 (about 10 s with fakeredis; 96 s for 30,000 rows in the 11 Dec rehearsal). Falls back to fakeredis
(in memory) without a Redis server (Redis still needs Docker; MongoDB runs as a Windows service).

### 9.3a Accounts and sign-in (`backend/services/auth.py`, added 11 Dec 2026)
Email + password accounts in MongoDB with roles **user / analyst / admin** (first account = admin). Argon2id password
hashes, random sign-in tokens stored only as SHA-256 hashes (30 days, revocable), lockout after 5 wrong passwords,
"delete my account and data". Users see only their own checks; analysts see every check (alerts, review, graph,
trends, replays); admins also manage accounts (dashboard *Users* page). The dashboard has Sign in / Create account,
My account (profile, UPI user id, password, sign out, delete) and Users pages; the Android app has a sign-in screen
and sends the token with every check (background checks run only when signed in). MongoDB Community 9.0 is
installed on the laptop as a Windows service. Offline experiment scripts set `AUTH=off` for their own runs.

| Collection | Holds |
|---|---|
| `users` | account id, email (unique), name, Argon2id password hash, role, linked UPI user id and device id, active, created / last sign-in |
| `sessions` | SHA-256 of the token, account, expiry (TTL index, removed automatically) |
| `login_attempts` | failed sign-ins (TTL 15 min) for the lockout |

A normal user always checks payments as their own linked UPI user id (set under *My account*), so the live history
is theirs; analysts and admins may check as any dataset user for the demo. Tested 11 Dec 2026: 20 access rules in
an in-process API test, and a browser run on the real MongoDB (account created, High-risk check stored with its
account id, password stored as `$argon2id$...`, live alerts over the signed-in WebSocket).

### 9.4 Storage and privacy (`backend/services/storage.py`, `docs/storage.md`)
MongoDB stores every check with features, SHAP values, advice, model version and the account that made it (for
retraining and per-account history). User, payee and device ids inside checks are hashed (`HASH_SALT`). Raw SMS text
has a **7-day TTL index** (`created_at`, 604,800 s). "Delete my account and data" removes the account, its sessions
and all its checks, explanations, feedback and SMS. MongoDB Community 9.0.9 runs on the laptop as the Windows
service `MongoDB` (database `upi_fraud`); Docker's MongoDB 7.0 still works as an alternative. Falls back to
in-memory storage without MongoDB.

---

## 10. Dashboard (`frontend/`, React + Vite, `docs/dashboard.md`)
Opens on **Sign in / Create account**. The menu shows only the pages the account's role may use, plus the account
name and role. Served by the backend at http://localhost:8000 after `npm run build` (and by Vite at :5173 during
development). Muted navy theme, phone layout below 640 px. Pages:
1. **Analyze**: paste an SMS (Example 1/2/3), replay a test transaction, or fill the pre-payment form (Refund
   collect request / Usual shop payment / Large payment to a stranger). Shows the risk card, reasons, fraud type,
   advice (English/Hindi toggle) and graph evidence.
2. **Live alerts**: Medium+ checks pushed over the WebSocket.
3. **History**: all stored checks with filters.
4. **Review queue**: checks to label (feeds the retraining loop).
5. **Graph view**: a payee's network and the GraphSAGE edge importance.
6. **Trends & models**: daily counts and model versions.
7. **Users** (admin): every account with role, linked UPI user id, joined and last sign-in; change role, disable.
8. **My account**: profile, UPI user id, device id, change password, sign out, delete account and data.

Users see Analyze (SMS and pre-payment check as themselves) and their own History; analysts see pages 1-6.

Known small gap: with the Hindi toggle, the action buttons stay in English.

---

## 11. Android app (`android/`, Kotlin, `docs/android_app.md`)
Package `com.payshield.app`, Android 7.0+.
- Opens the check screen when a `upi://pay` link or a UPI QR code is used; checks bank SMS and collect-request
  notifications in the background.
- Shows level, fraud type, three reasons and advice (English/Hindi); buttons Don't pay / Continue to pay (Pay anyway when Medium or High) / Report this payee. Since Ritesh's fix, a
  cancelled payment is not added to the user's history; a paid one is (`defer_record`).
- Sends the user's action back; forwards the typed amount and all link parameters to the chosen UPI app.
- **Fails open:** one overall 1.5 s deadline, then "Couldn't verify this payment" and the user may continue.
- Tests: **13 of 13 on the emulator** (Pixel 7a, API 36). **Real phone (OPPO A78, Android 15, 11 Dec 2026):**
  payment link High C8, Don't pay, Report, Hindi advice, in-app SMS check (High C3), fail-open with the server
  stopped, QR amount prompt and "Pay anyway" into GPay all pass.
- Demo QR codes: `docs/images/demo_qr_mule.png`, `demo_qr_fraud.png` (High), `demo_qr_safe.png` (Low).
- **Sign-in screen** on first start (server address, email, password; or create an account). The token is kept in
  the app and sent with every check; a 401 means "sign in again". Background SMS and collect-request checks run
  only when signed in. The home screen shows the account and a Sign out button; saving Settings also updates the
  account's UPI user id and device id on the server.
- **Open dashboard** shows the web dashboard in a WebView, signed in with the same account (token passed in the
  URL fragment, never sent to the server in a URL).
- Build: Gradle needs Java 17 (Android Studio's own Java 25 is too new); a portable JDK 17 sits in `android/.jdk`
  (git-ignored). The APK (about 8 MB) was copied to the Desktop as `PayShield.apk`. The sign-in build is not yet
  tested on a phone.
- **What needs a new APK and what does not:** every check (SMS, payment, QR) is scored on the server, so model,
  rule, advice and dashboard changes reach the app as soon as the backend restarts (and `npm run build` for the
  dashboard). Only changes in `android/` (screens, permissions, the app's own logic) need a rebuilt APK.
- **Phone setup:** phone and laptop on the same Wi-Fi; backend started with `--host 0.0.0.0` (a backend on
  `127.0.0.1` cannot be reached from the phone); Windows Firewall must allow Python; on the sign-in screen the
  server is `http://<laptop Wi-Fi IP>:8000` (`ipconfig` shows it; it can change when the laptop reconnects). The
  default `http://10.0.2.2:8000` works only on the emulator (a real phone shows "failed to connect to /10.0.2.2").
  Test first with `http://<laptop IP>:8000/api/health` in the phone's browser; if it times out, the Wi-Fi blocks
  devices from reaching each other (common on college Wi-Fi): use the phone's hotspot for the laptop.
  Step-by-step for teammates: README, "On a phone".

---

## 12. Experiments and results

All results: time-ordered split, thresholds fitted on validation and frozen, **mean of 5 seeds (42-46)**, PR-AUC as
main metric (fraud is rare). Result files: `docs/results*.md` (v2) and `docs/v3/` (v3).

### 12.1 Experiment A/B: model comparison and feature ablation
| Model / features | v2 PR-AUC | v2 F1 | v3 PR-AUC | v3 F1 |
|---|---|---|---|---|
| Logistic regression A+B+C | 0.956 | 0.857 | 0.671 | 0.653 |
| Random forest A+B+C | 0.988 | 0.960 | 0.744 | 0.766 |
| LightGBM A+B+C | 0.994 | 0.964 | 0.738 | 0.759 |
| XGBoost A (SMS only) | 0.928 | 0.856 | 0.636 | 0.629 |
| XGBoost A+B (+history) | 0.975 | 0.912 | 0.702 | 0.696 |
| **XGBoost A+B+C (+graph)** | 0.993 | 0.961 | **0.753** | 0.759 |
| GraphSAGE alone | 0.873 | 0.758 | 0.688 | 0.690 |
| XGBoost A+B + GraphSAGE | 0.986 | 0.931 | 0.753 | 0.759 |
| **XGBoost A+B+C + GraphSAGE** | 0.993 (w=1.00) | 0.961 | **0.763** (w=0.80) | **0.777** |

Main claim: history adds +0.047 (v2) / +0.066 (v3), graph features another +0.018 / +0.051, GraphSAGE fusion
another +0.010 on v3. GraphSAGE from structure only: 0.746 (v2) / 0.624 (v3). XGBoost was kept over RF/LightGBM
(all within 0.015) because TreeSHAP explains it exactly and fast.

**Imbalance:** v2 class weight / none / SMOTE 0.993 / 0.993 / 0.990; v3 none 0.761, scale_pos_weight 0.753,
SMOTE 0.722.
**Robustness (v2):** removing sender headers, easy text cues or all SMS features costs ≤ 0.002 PR-AUC.
**Random vs time split** and PR curves / confusion matrices: `docs/results_evaluation.md`.

**Recall per pattern (v3, A → A+B → A+B+C)** (`docs/paper/figures/fig3_recall.csv`): rapid burst 0.03 → 0.53 →
0.73; probe-then-drain 0.69 → 0.92 → 1.00; shared-device ring 0.69 → 0.72 → 0.99; mule forwarding 0.59 → 0.88 →
0.94; fake payment proof 0.79 → 0.79 → 1.00; impersonation 0.45 → 0.47 → 0.53; QR swap 0 → 0 → 0.28.

### 12.2 Experiment C/D: GraphSAGE and fusion
See the table above; files `docs/v3/results_gnn.md`, `docs/v3/results_fusion.md`.

### 12.3 Pre-payment check
| | v2 | v3 |
|---|---|---|
| Precheck PR-AUC (no SMS) | 0.973 ± 0.004 | 0.713 ± 0.005 |
| Precheck fused with live GraphSAGE | 0.971 | **0.722** (deployed seed-42 model 0.706 → 0.722) |
| Full model on the same payments | 0.992 | 0.738 |
| Recall / precision at High | 0.978 / 0.822 | 0.666 / 0.766 |
| Share of checks Medium+ | 9.4% | 10.7% (recall 0.720; uncapped 76.2%, recall 0.921) |

Note: the "XGBoost alone" row in `results_live_graph.md` (0.970 / 0.709) is the same model as 0.973 / 0.713; only
the calibration precision differs (float64 vs float32).

### 12.4 Experiment E: precision@k (review queue)
Pre-payment fused: precision@100 **1.000**, @500 0.476 (best possible 0.646). `docs/v3/results_precision_at_k.md`.

### 12.5 Experiment F: edge importance vs true mule rings
5 seeds, 21 v3 ring test transactions: precision@3 **0.683 ± 0.080** vs 0.342 random; with validation days (46
txns) 0.575 ± 0.053 vs 0.304. Forwarding hops 1.000, victims' payments into a ring 0.333 (collector has hundreds
of unrelated earlier payers).
Explanation quality on all 11 scenarios: top-5 edges are earlier fraud links 57% of the time vs 9% base rate;
removing them moves the score 72x more than 5 random edges (`docs/v3/results_explanation_quality.md`).

### 12.6 Experiment G: latency — see section 13.

### 12.7 Experiment H: drift and retraining — see 7.6.

### 12.8 Experiment I: fraud type (macro-F1)
| Mode | v2 | v3 |
|---|---|---|
| Text-only, combined (rules > model > SHAP) | 0.711 | 0.612 |
| Full context, combined | 0.977 | 0.938 |
| Precheck classifier alone | 0.766 | 0.920 |

### 12.9 SHAP stability (v2, `docs/results_shap_stability.md`)
| Measure | Text model | Full model |
|---|---|---|
| Max additivity error | 6.7e-6 | 8.6e-6 |
| Top-1 reason same across 5 seeds | 0.902 | 0.839 |
| Top-3 Jaccard across seeds | 0.844 | 0.863 |
| Top-3 Jaccard with amounts ±5% | 0.926 | 0.987 |
| Risk band changed with amounts ±5% | 10.88% | 1.08% |

### 12.10 SMS parser (`ml/evaluation/parser_eval.py`, `docs/results_parser.md`)
All five fields correct: holdout 0.53 (v1) → 0.60 (v2) → **0.67 (v3)**. Pareekshit's blind set 0.33 → 0.93 (but v3
was written from its errors, so no longer blind). **Honest blind score (Ritesh's blind2, 30 SMS): 0.50** (v2 0.47);
amount, VPA, link 1.00; txn_type 0.60; urgency 0.83, urgency recall 0.29; 17 field errors (mandates, refunds, card
spends, scams, urgency). Left unfixed so the blind number stays honest. Parser v3 changes 0 fields on all 90,200
dataset SMS, so model inputs are unchanged.

### 12.11 seed_2500 (generalisation of the text model)
| Text model | PR-AUC | Recall (Medium+) | Legit SMS flagged |
|---|---|---|---|
| v2 | 0.800 | 0.897 | 47.1% |
| v3 | 0.654 | 0.655 | **75.4%** |
The text-only model does not transfer to SMS from another generator. This is a stated limitation and one reason the
pre-payment model does not use SMS text.

**SMS checker v2 (11 Dec 2026, `ml/sms/`, `docs/results_sms_v2.md`).** The old text model was trained on
transaction labels, and most v3 fraud SMS are ordinary debit alerts, so it learned "large amount = fraud" and
"no amount = phishing" (a real OTP message came back High, a Rs 15,000 credit Medium). The new checker asks whether
the **message itself** is a scam: 33 features (money direction, bank reference, masked account, OTP "do not share",
suspicious vs official link, personal mobile vs toll-free number, PIN "to receive", "sent by mistake", prize / job /
loan wording, sender type; message length and raw amount removed), trained on a realistic corpus of
4,812 bank / app / scam SMS in 19 families (`ml/sms/generate_sms_corpus.py`) plus v3 SMS with message labels, plus a
safe-message rule. Mean of 5 seeds, message labels:

| Test set | Model | PR-AUC | Scams caught (Medium+) | Safe SMS flagged (Medium+) |
|---|---|---|---|---|
| Corpus, templates never seen in training | old | 0.576 | 68.6% | 79.1% |
| | **v2** | **0.980** | **91.2%** | **6.3%** |
| seed_2500 (other generator) | old | 0.785 | 90.5% | 66.6% |
| | **v2** | **0.986** | **98.8%** | **2.9%** |
| v3 test days | old | 0.869 | 96.3% | 61.8% |
| | **v2** | **0.962** | **95.0%** | **0.0%** |

Deployed in `/api/analyze-sms` (`model_version` `xgb-sms-v2`). Still weak on unseen templates: credit-card
statement / postpaid bill reminders (about half flagged) and "accept the request to get money" scams without the
word PIN (37% caught). All test sets are generated; a set of real, labelled SMS from our phones is the next step.

### 12.12 Too-easy checks
v2 scam-word rule F1 0.605 (fails the < 0.5 rule); v3 best rule 0.222 (passes); blacklist precision 0.034. The
older "0.936 on clean labels" figure came from the 3-seed untuned model; don't quote it.

---

## 13. Latency and load (`docs/results_latency.md`, `docs/results_load.md`)
Machine: 4-core Intel laptop, Windows 11, Python 3.12; Locust on the same machine.

**One check at a time (11 Dec 2026, v3, live fusion, edge importance on request):**
- precheck API p95 **9.4 ms**; stage sums p95: text-only 9.8 ms, **precheck 15.1 ms**, full context 23.4 ms;
- fusion adds 0.7 ms; 300/300 precheck checks fused; replays over all 30 test days 300/300 fused;
- edge importance: first request p95 322 ms, cached 2.0 ms (not on the payment path).

**Locust (each phone sends a check every 1-2 s):**
| Setup | 10 users | 50 users | 100 users |
|---|---|---|---|
| 1 worker, in memory | p95 29 ms | 190 ms | saturates at 41.0 checks/s, p95 2.4 s, 27.7% over 1.5 s |
| 4 workers, in memory | 22 ms | 33 ms | **71 ms**, 65.1 checks/s, 0 errors, 0% fail-open |
| real MongoDB + Redis | — | 1 w: 69 ms, 4 w: 28 ms | 4 w: **43 ms** |

When the CPU is saturated the graph score exceeds its 50 ms budget and the check falls back to XGBoost alone.
**Memory:** 1 worker ≈ 0.45 GB; 4 workers ≈ 3.5 GB (nearly filled a 7.7 GB laptop). Use `--workers 2` on 8 GB.

---

## 14. Live = offline checks
| Check | Result | File |
|---|---|---|
| Feature parity, Redis vs offline | 0 / 210,000 (v2), 0 / 450,000 (v3); real Redis 7.4: 0 / 450,000, read p95 1.10 ms, write 1.14 ms | `docs/results_feature_parity.md`, `docs/v3/results_feature_parity_real.md` |
| Every test payment through `/api/precheck` | 0 mismatches, identical scores, 4,496 / 4,496 v3 checks fused, GNN prob diff 1.19e-7; server p95 24.9 (v2) / 32.8 ms (v3); real Mongo+Redis 0 / 139,376, p95 22.8 ms | `docs/v3/results_precheck_check*.md` |
| Indexed evidence = original | identical on every test txn | `docs/results_graph_speed.md` |
| Edge importance on request = before | identical on all 4,998 test txns | `docs/v3/results_importance_parity.md` |

---

## 15. How to run, rebuild and demo

Needs **Python 3.12** and **Node.js 18+**. Full instructions in the [README](README.md).

```powershell
py -3.12 -m venv venv312
venv312\Scripts\python.exe -m pip install -r requirements.txt -r backend/requirements.txt httpx
cd frontend; npm install; npm run build; cd ..
winget install --id MongoDB.Server -e
```
Backend (terminal 1):
```powershell
cd backend
..\venv312\Scripts\python.exe -m uvicorn main:app --port 8000
```
Frontend (terminal 2):
```powershell
cd frontend
npm run dev
```
Open http://localhost:8000 (dashboard served by the backend) or http://localhost:5173 (development server),
http://127.0.0.1:8000/docs (API), http://127.0.0.1:8000/api/health. Create an account first: the first one is admin.

**Rebuild everything:** `ml/run_all.py`, or in order: `generate_v3.py` → `graph/graph_features.py` →
`features/build_features.py` → `train_baselines.py` → `train_text_model.py` → `train_precheck_model.py` →
`categorize/train_categorizer.py` → `evaluation/evaluate.py` → `explain_global.py` → `graph/train_graphsage.py` →
`fusion.py`. Prefix with `$env:UPI_CONFIG="config_v3.yaml";` for v3 (scripts default to v2; the backend defaults to v3).

**Paper figures:** `venv312\Scripts\python.exe docs/paper/make_paper_figures.py` (Fig. 2-4, Times font, from the
result files and the deployed models). **Paper Word file:** `node docs/paper/make_ieee_docx.js docs/paper/paper_final.md out.docx`
(needs the `docx` npm package; usage in the file header), then Save As PDF in Word.

**Demo checklist (tested 11 Dec 2026):**
1. `Get-Service MongoDB` is `Running` (or `docker compose up -d` with the service stopped; both use port 27017).
2. Start the backend (1-2 workers on an 8 GB laptop). Wait for `/api/health`: config `config_v3.yaml`,
   `feature_store` ready, `graph_score` available, `storage` mongodb, `auth` enabled.
3. Open http://localhost:8000, sign in as admin, open every page, console must be clean.
4. Show: Example SMS (came back Low 7% in the rehearsal); replay T025967 (High/Critical C8, truly fraud) and open
   its payee in Graph view (edge importance, GraphSAGE 94%); "Large payment to a stranger" (High 86%, C8, fused
   `xgb-precheck-v2+graphsage`), which then appears in Live alerts; Hindi toggle.
5. Android (optional): sign in with server address = laptop Wi-Fi IP, backend with `--host 0.0.0.0`; scan the demo
   QR codes; open the dashboard from the app; stop the backend once to show "Couldn't verify this payment".
6. Optional: show roles by signing in as a normal user in a second browser (only Analyze, History, My account).

**Looking at the database:** install MongoDB Compass (`winget install --id MongoDB.Compass.Community -e`), connect
to `mongodb://localhost:27017` and open the `upi_fraud` database: `users` (accounts, password only as
`$argon2id$...`), `sessions`, `predictions` (every check with its account), `explanations`, `feedback`, `raw_sms`
(deleted after 7 days), `entities` (payee reputation), `login_attempts`. The database appears only after the
backend has saved something into it.

**Problems met while setting up (11 Dec 2026) and their fixes:**
| Symptom | Cause | Fix |
|---|---|---|
| `No module named uvicorn` | `python` started Python 3.14, not the project's 3.12 | always run `..\venv312\Scripts\python.exe -m uvicorn ...` |
| `/api/health` shows `storage: memory`, "MongoDB not reachable" | the backend (with `--reload`) started before MongoDB was installed | restart the backend once |
| `upi_fraud` missing in Compass | nothing saved yet | create an account and run a check, then Refresh |
| phone cannot connect | backend listening on `127.0.0.1` | start with `--host 0.0.0.0`, allow the firewall |
| `hash_salt: default (set HASH_SALT!)` in health | no own salt set | `$env:HASH_SALT="<long secret>"` before starting (fine for the demo) |
| Gradle fails with "25.0.x" | Android Studio's Java 25 is too new | `$env:JAVA_HOME` = the JDK 17 in `android/.jdk` |

---

## 16. Repository map
```
backend/            FastAPI: main.py, schemas.py, services/ (incl. auth.py), playbooks/playbook_v1.json
frontend/           React + Vite dashboard (src/pages: Login, Analyze, Alerts, History, Review, Graph, Trends,
                    Users, Account; src/auth.jsx sign-in state; src/services/api.js all calls + token)
android/            Kotlin app (com.payshield.app: LoginActivity, MainActivity, PayCheckActivity,
                    DashboardActivity, SmsReceiver, CollectListener, Api, Prefs)
ml/                 generators (v1/v2/v3), train_*.py, fusion.py, fusion_live.py, risk.py, tune_xgb.py,
                    retrain.py, drift.py, explain_global.py, convert_seed.py, run_all.py, config.py
ml/features/        build_features.py (offline), live_features.py (Redis)
ml/graph/           graph_features, train_graphsage, tune_graphsage, evidence, edge_importance,
                    embedding_cache, live_score, experiment_f, explanation_quality, paper_figures, scenario_analysis
ml/categorize/      taxonomy, rules, categorizer, train_categorizer
ml/sms/             SMS checker v2: generate_sms_corpus, sms_features (shared with the API), train_sms_model
ml/evaluation/      evaluate, parser_eval, latency_test, load_test, locustfile, shap_stability,
                    feature_parity, evidence_parity, importance_parity, precheck_check, precision_at_k, seed_eval
ml/models/          v2 models; ml/models/v3/ for v3
data/raw, data/processed, data/eval   datasets, features, hand-labelled SMS and seed_2500
docs/               design docs, results_*.md (v2), docs/v3/ (v3), images/, paper/
docs/paper/         paper_final.md (6-page paper), paper_final_ieee.docx/.pdf, figures/, make_ieee_docx.js,
                    make_paper_figures.py, paper_draft.md (longer draft with sources in comments)
config.yaml / config_v3.yaml / config_v3_stream.yaml   dataset paths, split, seeds, XGBoost and risk settings
docker-compose.yml  MongoDB 7.0 + Redis 7.4
```

---

## 17. Configuration and switches
| Want | PowerShell (before starting the backend) |
|---|---|
| Use v2 instead of v3 | `$env:UPI_CONFIG="config.yaml"` |
| Own hashing secret | `$env:HASH_SALT="any-long-secret"` (the default salt is only for development) |
| Faster start, no feature store | `$env:FEATURE_STORE_PRELOAD="0"` |
| No edge importance | `$env:GRAPH_IMPORTANCE="0"` |
| No sign-in (experiment scripts only) | `$env:AUTH="off"` |
| Sign-in lasts N days (default 30) | `$env:SESSION_DAYS="7"` |
| Other MongoDB / database | `$env:MONGO_URL="mongodb://host:27017"`, `$env:MONGO_DB="name"` (default `upi_fraud`) |
| Real Redis (and MongoDB 7.0) in Docker | `docker compose up -d` |

---

## 18. Git workflow and team rules
- Each member works on `main` of their own fork; PR to `ritesh1145/b.tech_final_year_project` `main`; Ritesh merges.
- Before starting: `git pull upstream main`, then `git push origin main`.
- Each person commits and pushes themselves.
- Every number in docs and paper must come from a real run and a result file.

---

## 19. The research paper
- Final 6-page IEEE version: [`docs/paper/paper_final.md`](docs/paper/paper_final.md) →
  [`paper_final_ieee.docx`](docs/paper/paper_final_ieee.docx) / [`.pdf`](docs/paper/paper_final_ieee.pdf). The copy with author e-mails is
  in the team's `paper\Final` folder (`UPI_Fraud_Detection_Paper_FINAL_v3_6pages.docx/.pdf`). v3 adds accounts and the database to Section IV-E and,
  in Limitations, one sentence on the SMS checker v2 (2.9% of safe seed_2500 SMS flagged against 66.6%, generated
  messages only); the older `..._v2_6pages` files are kept. Every change was checked in Word: still 6 pages.
- Structure: I Introduction, II Related Work, III Dataset Construction (Table I), IV Proposed Method (Fig. 1,
  Eq. 1 fusion, Eq. 2 reputation), V Experimental Setup, VI Results and Discussion (Tables II-IV, Fig. 2-5),
  VII Limitations, VIII Conclusion and Future Scope, 29 references.
- Writing rules the team agreed: past tense and present perfect instead of simple present (not overusing
  "has been"), short sentences, few colons and brackets, every table/figure/equation mentioned in the text
  ("as in Eq. (1)"), table captions above, figure captions below, figures generated by Python.
- `docs/paper/paper_draft.md` is the longer draft with the source of every number in comments and the AI-use
  disclosure; check the venue's rule on AI disclosure before submitting.
- Before submission: confirm authorship with Dr. Swati Singal, check INDIACom's template and page limit, and run a
  plagiarism check.

---

## 20. Known issues and limitations
1. **Synthetic data.** Patterns follow published typologies and our assumptions; scores are not production
   estimates. The claim is the relative gain from history, graph features and GraphSAGE.
2. **Old text model did not generalise** (seed_2500: 75.4% of legit SMS flagged; amount-sensitive, band changes on
   10.88% of flagged checks with ±5% amounts). The deployed SMS checker v2 (12.11) fixes this on generated test sets
   (safe SMS flagged 2.9% on seed_2500), but it is not yet tested on real, labelled SMS.
3. **Parser** blind score 0.50 for all five fields; misses AutoPay mandates, refunds, card spends, some urgency.
4. **Real phone** tested only for the foreground checks; background SMS and collect-request warnings only on the emulator.
5. **No user study** of the explanations; retraining showed no gain on the stationary stream.
6. **Demo dates:** data ends 29 Jun 2026 (v2) / 27 Sep 2026 (v3); a check "now" sees a long gap since the last
   payment (`b_hours_since_last` large). Use `timestamp` in `/api/precheck` to replay inside the data period.
7. **Fixed (Ritesh, 11 Dec):** (a) "delete my data" now also clears the user's live feature-store history;
   (b) with `defer_record: true` (sent by the Android app) a checked payment enters the history only when the user
   reports `paid` / `paid_anyway`, and a cancel drops it. Without the field nothing changes, so every reported
   number is unaffected. Details: `docs/project_status.md`, issue 11.
8. Payee reputation is a warning only, not a model feature.
9. Hindi toggle leaves action buttons in English.
10. QR swap (0.28 recall) and impersonation (0.53) remain hard: they look like one ordinary payment.
11. **Accounts:** no e-mail verification or password reset by e-mail (an admin can disable an account; a user
    changes the password while signed in). The backend runs on plain HTTP on the local network, so tokens are only
    as safe as that network; a public deployment needs HTTPS.
12. **Fixed:** deleting an account (`DELETE /api/auth/me`) also clears the linked UPI user's feature-store history.
13. Advice text is chosen per fraud type, not per reason. In the demo "Large payment to a stranger" (C8) the advice
    says the payee "received money from many different people recently", while the SHAP reasons say nobody has
    paid this payee before (found while writing section 0, 11 Dec 2026). Advice that adapts to the actual reasons
    would fix this.

---

## 21. What is still open
| Who | Item |
|---|---|
| Ritesh | real-phone rows: demo QR scans, background SMS, real collect-request notification, PhonePe / Paytm |
| Team | confirm authorship and AI disclosure with the guide; submit to INDIACom-2027; native Hindi read of the advice |
| Aditi / Ritesh | install the sign-in APK on a phone and repeat the foreground checks signed in |
| Team | collect 50-100 real bank / UPI SMS each (account numbers and names masked), label safe / scam, run them through the SMS checker v2 |
| Optional | stream with injected drift for Experiment H; third blind parser set; HTTPS and password reset by e-mail |

---

## 22. Viva preparation
**Why synthetic data?** No public dataset has SMS + user history + account/device network for UPI. We documented
the simulator, added hard negatives and 2% label noise, and checked that no single rule solves it (best F1 0.222).

**Why PR-AUC and not accuracy?** Fraud is 7.5% of the test set; predicting "legit" always gives 92.5% accuracy.
PR-AUC focuses on the rare class.

**Why a time-ordered split?** Random splits leak future behaviour (the same mule ring in train and test). We train
on early days, choose thresholds on the middle days and test on the last days, like a real deployment.

**What is leakage-free?** Every feature at time t uses only events before t; the graph for day d has only earlier
days' edges; labels are never in the graph.

**Why XGBoost and not deep learning for the main model?** Tree ensembles were best on tabular data (RF, LightGBM,
XGBoost within 0.015) and TreeSHAP gives exact explanations in milliseconds.

**Why GraphSAGE?** It is inductive: it embeds new users and payees from their neighbours without retraining, and
mule rings are a network pattern.

**What does fusion add?** On v3, +0.010 PR-AUC over hand-made graph features (0.753 → 0.763); without hand-made graph
features it adds +0.051 (0.702 → 0.753). On v2 (no mule rings) validation chose w = 1.00, i.e. nothing.

**How do you check before the SMS exists?** The precheck model uses only what is known before paying (31 features)
plus live history and graph counters from Redis. It loses only 0.025 PR-AUC vs the full model (0.713 vs 0.738).

**How fast?** 9.4 ms p95 per check; 4 workers serve 100 phone users at p95 71 ms (in memory) / 43 ms (real servers).

**What if the server is slow or down?** The app fails open after 1.5 s; the graph score has a 50 ms budget and
falls back to XGBoost alone.

**How do you know the live system is right?** Feature parity 0 of 450,000 values; every test payment replayed
through the real API gave identical scores.

**Are the explanations reliable?** SHAP is exact (error < 1e-5); top-3 reasons agree 0.86 across seeds; edge
importance finds ring accounts at 0.683 precision@3 vs 0.342 random.

**Privacy?** Hashed ids with a salt, raw SMS deleted after 7 days, delete-my-account endpoint, advice only, no money.

**How do sign-in and roles work?** Email + password; the password is stored only as an Argon2id hash. Sign-in gives
a random token; the server keeps only its SHA-256 hash, so a stolen database cannot be used to sign in. Every
request carries the token; FastAPI dependencies check the role (user / analyst / admin). Users see only their own
checks; 5 wrong passwords lock the e-mail for 15 minutes.

**Can it run online, without the laptop?** Yes on a host with about 1 GB of memory; with the graph model the
backend used about 630 MB on the laptop. Free plans with 512 MB (Render) were too small and Hugging Face now charges
for Docker Spaces, so for the project it runs on the laptop and phones connect over Wi-Fi (section 25).

**Why tokens in MongoDB and not JWT?** A stored session can be revoked at once (sign-out, password change, disabled
account); a JWT stays valid until it expires.

**Biggest weakness?** Synthetic data, and the first text model did not transfer to other SMS styles; we state both.

**How did you fix the SMS false alarms?** We changed the question. The old model learned transaction labels, so a
normal debit alert of a mule payment counted as "fraud SMS" and it learned that big amounts are risky. SMS checker v2
learns whether the message itself is a scam, from features a person would use (bank reference, "do not share",
suspicious link, PIN "to receive", "sent by mistake"), trained on many real bank formats. We tested it on message
templates it never saw: false alarms fell from 79.1% to 6.3%.

**Why was SMOTE not used?** It lowered v3 PR-AUC (0.722 vs 0.753); class weighting is simpler and as good.

**What is calibration for?** So that "High" means a fixed validation precision (0.8) and the alert share stays near
10%.

---

## 23. Glossary
| Term | Meaning |
|---|---|
| UPI / VPA | Unified Payments Interface / virtual payment address (e.g. `name@bank`) |
| Collect request | a payee asks the payer to approve a debit; scammers say it "receives" money |
| Mule account | account used to receive and forward stolen money |
| APP fraud | authorised push-payment fraud: the victim approves the payment |
| PR-AUC | area under the precision-recall curve |
| SHAP / TreeSHAP | Shapley-value feature contributions; exact fast version for trees |
| GraphSAGE | inductive graph neural network that samples and aggregates neighbours |
| Fusion weight w | share of XGBoost in the fused score |
| Fail-open | if the check cannot answer in time, the user can still pay |
| Feature parity | live features equal the offline training features |
| PSI | population stability index, a drift measure |
| p95 | 95th-percentile latency: 95% of checks were faster than this |
| Precision / recall / F1 | share of alerts that were really fraud / share of fraud that was alerted / their harmonic mean |
| precision@k | share of real fraud among the k highest-scored checks (an analyst's review queue) |
| Ablation | removing one group of features to measure what it adds |
| Time-ordered split | train on earlier days, test on later days, as in real use (no random shuffling) |
| Seed | one full run with a different random start; results are the mean of 5 seeds (42-46) |
| Hard negative | a genuine payment that looks suspicious (refund, salary, scary payee name) |
| Label noise | labels deliberately flipped (2% in v3) to mimic wrong reports |
| XGBoost | gradient-boosted decision trees; the main scoring model |
| Calibration (isotonic) | maps raw model scores to probabilities that match observed fraud rates |
| Risk band | Low / Medium / High from calibrated thresholds; Medium+ = Medium or High; Critical = High after payment |
| Pre-payment check (precheck) | a check made before the PIN, without any SMS (`POST /api/precheck`) |
| Replay | re-scoring a stored test transaction in the dashboard (`/api/analyze-txn/{id}`) |
| Feature store | live per-user and per-payee counters (Redis) read before and updated after each check |
| fakeredis | an in-memory stand-in for Redis used when no Redis server runs |
| Embedding | a vector GraphSAGE learns for each user, payee account and device |
| Edge importance | which payment links most changed the GraphSAGE score (gradient saliency) |
| Evidence subgraph | the payee's earlier payers and shared-device accounts shown as proof |
| C1-C9 | the nine fraud types (section 5.4) |
| Playbook | the advice text per fraud type and stage, English and Hindi |
| seed_2500 | 2,500 records from the first (v1) dataset, turned into SMS; used only for testing |
| SMS checker v2 | the model that judges whether an SMS itself is a scam (section 12.11) |
| Argon2id | a slow, salted password-hashing method; passwords are never stored in plain form |
| Token | random string given at sign-in and sent with each request; stored only as a SHA-256 hash |
| Role | user / analyst / admin; decides which pages and API calls an account may use |
| TTL index | MongoDB deletes documents automatically after a set time (raw SMS after 7 days) |
| WebSocket | a connection that stays open so the server can push live alerts |
| APK | the installable Android app file |

---

## 24. Latest work in one place (11 Dec 2026)
| Area | What was added | Where | Checked how |
|---|---|---|---|
| Paper | 6-page IEEE version in the team's writing style; later one sentence each on accounts and the SMS fix | `docs/paper/`, `paper\Final\..._v3_6pages` | Word page count 6 after each change |
| Guide and docs | this guide; README, status, storage, dashboard, Android and precheck docs | repo root, `docs/` | read through; stale lines searched |
| Dashboard look | muted navy theme (no neon), shield logo, step cards, risk meter, phone layout | `frontend/src` | all pages in the browser, no console errors |
| Dashboard in the app | backend serves the built dashboard on port 8000; Open dashboard in the app | `backend/main.py`, `DashboardActivity.kt` | phone-size browser run; APK built |
| APK | `PayShield.apk` on the Desktop | `android/` | build successful (not yet installed with sign-in) |
| Database | MongoDB 9.0.9 as a Windows service; data kept across restarts | `backend/services/storage.py` | health shows `mongodb`; records seen in the database |
| Accounts | sign-in, roles user / analyst / admin, Argon2id, revocable tokens, lockout, delete account; Sign in, My account, Users pages; sign-in screen in the app | `backend/services/auth.py`, `frontend/src/pages`, `LoginActivity.kt` | 20 access rules in an API test; browser run on real MongoDB |
| SMS checker v2 | message-level scam model, 33 features, 4,812-SMS realistic corpus, safe-message rule | `ml/sms/`, `docs/results_sms_v2.md` | 5 seeds on 4 test sets (section 12.11) |
| Online hosting | tried and dropped (section 25) | - | - |

**How to use it now:** start MongoDB (automatic), run the backend with `venv312`, open http://localhost:8000,
sign in (first account = admin), set your UPI user id under *My account*. For the phone: backend with
`--host 0.0.0.0`, same Wi-Fi, install `PayShield.apk`, sign in with `http://<laptop IP>:8000`.

**Left to do:** see section 21 (sign-in APK on a phone, real labelled SMS for the SMS checker, its two weak message
types, authorship and AI disclosure before submission).

---

## 25. Running it online: what was tried (11 Dec 2026)
The goal was to use the app without the laptop. Findings, so the team does not repeat them:
- **Vercel:** not possible for the backend. Its Python functions have a size limit far below torch + XGBoost + SHAP,
  and they cannot keep the in-memory feature store or the live-alerts WebSocket. It could host only the dashboard
  pages, which the backend already serves.
- **Hugging Face Spaces:** creating a Docker Space on a free account was refused with "402 Payment Required ...
  hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription".
- **Render free plan (512 MB):** too small with the graph model. Measured on the laptop (Windows, one process,
  after the feature store and one check): about 630 MB private memory with GraphSAGE (torch), about 180-220 MB
  without it. (Section 13 gives 0.45 GB for one worker from the load test; that was the working set seen by the
  operating system, while 630 MB is private memory after loading everything, a stricter measure.) The team decided
  to keep the graph model, so Render free was dropped. Linux may use somewhat less
  memory than Windows; this was not measured.
- Options that would fit (not tried): Azure for Students credit, Google Cloud Run (needs a card for
  verification), Hugging Face PRO (paid), a paid Render plan with more memory. MongoDB Atlas (free M0) would hold
  the data in each case.
- **Decision:** not deployed. All deployment files were removed; the project runs on the laptop, and phones
  connect over the same Wi-Fi.

