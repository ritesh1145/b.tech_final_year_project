# Explainable Temporal-Graph Detection of UPI Fraud with a Real-Time Pre-Payment Risk Advisory

Merged draft, 11 Dec 2026, from `data_model_sections.md` (Ritesh), `system_sections.md` (Aditi) and
`graph_sections.md` (Pareekshit). Target: INDIACom, IEEE conference format, at most 6 pages. Every number comes from
a result file in the repo; the sources are listed in the three section drafts and in the comments `<!-- -->` here,
which are removed before the paper is typeset. The list of material that does not fit in 6 pages is at the end.

---

**Ritesh Singh, Aditi Yadav, Pareekshit Singh**
*Department of Computer Science and Engineering, School of Engineering and Technology, Sharda University,
Greater Noida, India* <!-- check the department name and add the authors' e-mail addresses -->

**Dr. Swati Singal, Dr. Shelja Sharma** <!-- guide and co-guide: list as co-authors or thank them in the Acknowledgment, as the guide prefers -->
*Department of Computer Science and Engineering, Sharda University, Greater Noida, India*

---

***Abstract*—Most UPI fraud is authorised by the victim, so scoring a payment after it is made comes too late. We
present a system that scores a UPI payment before the PIN is entered, from the payee, amount, channel and the
payer's live history, and explains it with reasons, a fraud type and advice in English and Hindi. SMS, user-history
and temporal-graph features feed a calibrated XGBoost model, fused with a GraphSAGE score on daily graph snapshots.
On a synthetic 30,000-transaction, 180-day dataset with nine fraud types and label noise, under a time-based split
over five seeds, history and graph features raise PR-AUC from 0.636 (SMS only) to 0.753 and GraphSAGE fusion to
0.763; the pre-payment model reaches 0.713 without any SMS, and 0.722 fused with the live graph score. Live features
match the training features exactly, a check takes 9.4 ms (p95) on the server, and four server processes with real
MongoDB and Redis serve 100 simulated phone users at a p95 of 43 ms. An Android app checks UPI links, QR codes and
collect requests, and lets the payment continue if no answer arrives within 1.5 s.**
<!-- 188 words -->

***Index Terms*—UPI, fraud detection, graph neural networks, GraphSAGE, XGBoost, explainable AI, SHAP, real-time
systems, mobile payments.**

## I. Introduction

The Unified Payments Interface (UPI) moves money between Indian bank accounts in seconds, and much of the fraud on it
is authorised by the payer: a fake KYC message, a collect request disguised as a refund, a swapped QR code or a
payment to a mule account. Once the PIN is entered the money is gone, so a warning is useful only before that
moment. Most published UPI detectors, however, classify a transaction record after the fact, are evaluated on a
random split, and give the user a label without a reason.

This paper describes a system built around the moment of payment. Our contributions are:

1. a feature set in three groups, SMS/transaction (A), user history (B) and temporal graph (C), served from a live
   feature store that reproduces the offline training features exactly;
2. a pre-payment model that needs no SMS, calibrated and cut into Low / Medium / High bands under an explicit 10%
   alert budget;
3. a GraphSAGE model on daily transaction-graph snapshots, fused with XGBoost in the live API, with gradient-based
   edge explanations evaluated against the true mule rings;
4. an explained risk card (SHAP reasons, one of nine fraud types, advice in English and Hindi) delivered to an
   Android app and an analyst dashboard, measured for latency and load.

## II. Related Work

Machine-learning UPI fraud detectors have used tree ensembles and classical classifiers [1]–[4], ensembles and
voting [5], [6], anomaly detection with isolation forests [7], sequence models such as Bi-LSTM and GRU-MLP [8], [9]
and hidden Markov models [10]; surveys summarise this work [11]. Most score a transaction record after the payment,
on a random split. Graph neural networks have been applied to UPI fraud [12], and GraphSAGE [13] learns node
embeddings inductively, which suits a graph that grows every day. Explainability for fraud detection has mostly
used SHAP and LIME on tabular models [14]–[16]; real-time UPI systems that weigh latency together with privacy and
explanations are recent [17], and QR tampering has been studied as a separate threat [18]. We use XGBoost [19] with
TreeSHAP [20], [21], isotonic calibration [22] and PR-AUC as the main metric for the imbalanced classes [23]. Unlike
the works above, we score the payment before the PIN, test on later days than we train on, fuse the learned graph
score in the live path, and check that the graph explanation finds the real mule ring.

## III. Method

### A. Data

No public dataset links UPI payments with their SMS, payee VPA, device and payer history, so we generated two
datasets. **v2** has 15,000 transactions over 90 days. **v3**, the main one, has 30,000 transactions over 180 days
from about 1,000 users. It gives every user a payee account, so money can be forwarded through mule accounts, adds
payment channels (QR, link, collect, typed), nine fraud types (C1–C9) including structure-poor ones such as QR swap
and investment scams, legitimate look-alikes (new merchants, family fan-out, refunds) and about 2% flipped labels.
No single rule reaches F1 0.5 on the v3 test days; the best reaches 0.222.
<!-- docs/results.md, docs/v3/results.md, ml/generate_v3.py, docs/v3/results_evaluation.md -->

### B. Features and the live feature store

The 37 features are computed only from data before the transaction. **A** (22): amount, time, SMS cues (link or
phone number, urgency, PIN / request / refund words), sender header type, a scam word in the payee name and the UPI
app. **B** (6): amount against the user's mean and maximum, time since the last payment, payments in 24 h, distinct
payees, deviation from the usual hour. **C** (9): distinct payers of the payee (all time and 24 h), payments to the
payee in the last hour, a never-seen payee, users per device, first payment to this payee, payments in the last 10
min, history length, and money sent onward by the payee's account in 24 h. The pre-payment model uses the 31 features
known before paying: A without the SMS, plus the channel, and all of B and C.

At check time, B and C come from a Redis store that is updated after every payment. Replaying all 30,000 v3
transactions in time order gave 0 mismatches in 450,000 feature values against the offline table, with the same
result on a real Redis server, where one feature read took 1.1 ms at p95.
<!-- docs/v3/results_precheck.md, docs/v3/results_feature_parity.md, docs/v3/results_feature_parity_real.md -->

### C. Models, calibration and risk bands

We compare logistic regression, random forest, LightGBM and XGBoost with class weighting. XGBoost settings are
tuned on validation PR-AUC, and a new setting is kept only if it gains more than one standard deviation across
seeds. The pre-payment score is calibrated with isotonic regression on the validation days and banded by one rule:
High where validation precision reaches 0.8; Medium where validation recall is still at least 0.9, capped so that
at most 10% of payments are Medium or higher. Without the cap, 76.2% of v3 test payments would be Medium or higher;
with it, 10.7% are, at a recall of 0.720.
<!-- ml/risk.py, docs/v3/results_tuning.md, docs/v3/results_precheck.md -->

### D. Temporal transaction graph and GraphSAGE

Each transaction links a user, a payee VPA and a device; in v3 a user is also linked to the user's own VPA, so
forwarded money forms a multi-hop path. A transaction on day *d* is scored on a snapshot with edges from days < *d*
only, during training and serving. Node features are the node type, log degree, distinct neighbours, mean log
amount and night share. Two GraphSAGE layers [13] (mean aggregation, width 64) embed the nodes; the embeddings of
the user, payee and device plus log amount, night flag and no-payee flag feed a two-layer head. GraphSAGE alone
reaches PR-AUC 0.688 ± 0.012 on v3 (0.624 from graph structure alone).
<!-- graph_sections.md section 1-2, docs/v3/results_gnn.md -->

### E. Fusion

The fused score is s = w·p_XGB + (1 − w)·p_GNN, with w ∈ {0, 0.1, …, 1} chosen on validation PR-AUC. In the API the
fused score is calibrated and banded with the same rule as XGBoost alone. GraphSAGE embeddings of the current day
are computed once and cached; if the graph score is missing or slower than 50 ms, the check falls back to XGBoost.

### F. Explanation and advice

Each risk card gives the three SHAP reasons as plain sentences ("7.8x your usual amount", "First payment to this
person"), one of nine fraud types chosen by rules, then a classifier, then the SHAP reasons, and advice for that
type and stage (before payment: how to avoid the loss; after: call 1930, report at cybercrime.gov.in, contact the
bank) in English and Hindi. For the analyst, GraphSAGE edges are ranked by gradient saliency on edge masks,
computed on request only.

### G. System and Android app

A FastAPI backend serves the pre-payment check, an SMS check and a full-context replay; every check and the user's
later action are stored in MongoDB for review and retraining, and Medium or High checks are pushed to the
dashboard. An Android app opens a check screen when a `upi://pay` link or a UPI QR code is opened, and checks bank SMS
and collect-request notifications in the background. If no answer has arrived within 1.5 s it shows "Couldn't
verify this payment" and lets the user continue (fail open). Fig. 1 shows the architecture.

![Fig. 1](../images/architecture.png)

*Fig. 1. System architecture: the phone app and dashboard call one scoring service that reads the feature store,
fuses XGBoost with the live GraphSAGE score, explains the result and stores the check.*

## IV. Experiments

Train, validation and test are consecutive periods: v2 days 0–59 / 60–74 / 75–89, v3 days 0–119 / 120–149 / 150–179
(test: 2,419 and 4,998 rows). Every threshold, weight and calibration is fitted on validation and frozen for test.
Results are mean ± std over seeds 42–46. The main metric is PR-AUC [23]. A random split of v3 gives 0.732 ± 0.020 for
A+B+C against 0.753 ± 0.001 on the time split, varying twenty times more across seeds, so we report the time split.
Latency and load were measured on one 4-CPU Intel laptop (Windows 11, Python 3.12), with the load generator on the
same machine.

## V. Results

### A. Model comparison and ablation

**TABLE I. Test PR-AUC, mean ± std over 5 seeds**

| Model | v2 | v3 |
|---|---|---|
| Logistic regression (A+B+C) | 0.956 ± 0.000 | 0.671 ± 0.000 |
| Random forest (A+B+C) | 0.988 ± 0.001 | 0.744 ± 0.002 |
| LightGBM (A+B+C) | 0.994 ± 0.000 | 0.738 ± 0.003 |
| XGBoost, A (SMS only) | 0.928 ± 0.001 | 0.636 ± 0.001 |
| XGBoost, A+B (+ history) | 0.975 ± 0.000 | 0.702 ± 0.001 |
| XGBoost, A+B+C (+ graph) | 0.993 ± 0.000 | 0.753 ± 0.001 |
| XGBoost A+B + GraphSAGE | 0.986 ± 0.001 | 0.753 ± 0.003 |
| XGBoost A+B+C + GraphSAGE | 0.993 ± 0.000 | **0.763 ± 0.001** |
| Pre-payment XGBoost (no SMS) | 0.973 ± 0.004 | 0.713 ± 0.005 |

<!-- docs/results.md, docs/v3/results.md, results_fusion.md, results_precheck.md (v2 and v3) -->

History adds 0.047 (v2) and 0.066 (v3) PR-AUC to the SMS features, and the graph features another 0.018 and 0.051
(Table I). GraphSAGE alone recovers the whole gain of the hand-crafted graph features on v3 (A+B + GraphSAGE 0.753)
and adds 0.010 on top of them; on the easier v2 validation picks w = 1 and fusion changes nothing. Checking before
the SMS exists costs 0.025 PR-AUC on the same v3 test payments (0.713 vs 0.738 for the full model; v2 0.973 vs 0.992).

### B. The graph in the live system

**TABLE II. Pre-payment check with and without the live graph score, v3 test, 5 seeds**

| Model | PR-AUC | Precision High | Recall High | Share ≥ Medium |
|---|---|---|---|---|
| XGBoost alone | 0.709 ± 0.003 | 0.813 ± 0.034 | 0.659 ± 0.009 | 0.102 ± 0.006 |
| Fused with GraphSAGE | 0.722 ± 0.005 | 0.834 ± 0.017 | 0.676 ± 0.005 | 0.080 ± 0.010 |

<!-- docs/v3/results_live_graph.md; the 0.709 here and 0.713 in Table I are the same model, calibrated in float64 vs float32 -->

With the live graph score the pre-payment check finds more fraud at High while raising fewer alerts (Table II); the
deployed model (w = 0.7) goes from 0.706 to 0.722. Sending every v3 test payment through the real endpoint, all
4,496 checks used the fused score, the live GraphSAGE probability matched the offline one within 1.19e-7, and the
API score matched the offline model exactly, also against real MongoDB and Redis. For an analyst reviewing the top
100 pre-payment alerts, the fused score gives a precision of 1.000.
<!-- docs/v3/results_precheck_check.md, results_precheck_check_real.md, results_precision_at_k.md -->

### C. Explanations

On v2, TreeSHAP values add up to the model output within 8.6e-6 log-odds; across five seeds the top-three reasons overlap
with a Jaccard index of 0.863, and a ±5% change of the amount changes the band of 1.08% of flagged checks (10.88% for
the SMS-only model). The fraud-type categoriser reaches macro-F1 0.938 over nine types. For the graph explanation, the
neighbours of a v3 mule-ring payment were ranked by edge importance and compared with the generator's ring labels:
precision@3 is 0.683 ± 0.080 against 0.342 for a random ranking (21 test transactions), 1.000 for forwarding rows
and 0.333 for victims' payments into a ring, whose payee has hundreds of unrelated earlier payers. Edge saliency is
unsigned, so it says which connections decide the score, not in which direction.
<!-- docs/results_shap_stability.md (v2), docs/v3/results_categorizer.md, docs/v3/results_gnn.md (Experiment F) -->

### D. Latency and load

One check at a time, with the fusion included, a pre-payment check took 9.4 ms at p95 as measured by the API and
15.1 ms summed over all stages; an SMS check 9.8 ms and a full-context replay 23.4 ms (stage sums). The target set by
the guide is 200 ms. Edge importance is the one slow step (322 ms at p95 the first time, 2.0 ms cached) and is never
on the payment path. With real MongoDB and Redis servers the load test is faster than with the in-memory
substitutes, which run inside the Python worker (Table III).

**TABLE III. Locust load test: phone users, each sending a check every 1–2 s (p95 ms at the client)**

| Store | Server processes | 50 users | 100 users | Checks over 1.5 s |
|---|---|---|---|---|
| In-memory | 1 | 190 | saturated | 27.7% at 100 users |
| In-memory | 4 | 33 | 71 | 0% |
| Real MongoDB + Redis | 1 | 69 | not run | 0% |
| Real MongoDB + Redis | 4 | 28 | 43 | 0% |

<!-- docs/results_latency.md, docs/results_load.md (in-memory: 11 Dec 2026; real servers: section "Real MongoDB and Redis") -->

![Fig. 2](../images/load_test.png)

*Fig. 2. Client p95 latency and throughput against the number of simulated phone users, one and four server
processes.*

### E. Android app

On an emulator (Pixel 7a, Android 16), a payment link to a mule account was scored High and named Mule network
(C8), an everyday payment Low (0.02), a phishing SMS raised a High warning (C3), a collect request from a mule a High
warning (C1), and a stalled server gave the fail-open message about 2.1 s after the launch command, app start
included. On a real phone (OPPO A78, Android 15) the mule link was again High (C8), the cancel, report and Hindi
advice worked, a stopped server gave the fail-open message, and the typed amount, payee and note reached GPay; the
background SMS and collect-request checks were not tested on the phone (Fig. 3).
<!-- docs/android_app.md, emulator table and real-phone table of 11 Dec 2026 -->

![Fig. 3](../images/phone_link_high.png)

*Fig. 3. Check screen in the Android app on a real phone for a payment link to a mule account: level, score, fraud type, reasons and
advice before the PIN.*

## VI. Limitations and Conclusion

All data is synthetic and every result drops from v2 to v3; the SMS-only model does not carry over to SMS from
another generator (PR-AUC 0.654, 75.4% of legitimate messages flagged on 2,500 older records), which is one reason
the pre-payment model does not use SMS text. The graph is rebuilt daily, so a mule pattern that forms within one day
is seen only by the tabular minute- and hour-level features. Edge explanations are unsigned. A retraining loop with
drift monitoring works as designed but could not show a benefit on our stationary stream. On a real phone only the
foreground checks were tested; background SMS and collect-request warnings were tested on an emulator only.

We have shown that a UPI payment can be scored before the PIN with features that match training exactly, that
history and graph features and a fused GraphSAGE score each improve detection under a time-based split, and that
the whole explained check fits well within a real-time budget. Future work is real labelled data, a signed graph
attribution, a drifting test stream, and a field test of the app.

## Acknowledgment

The authors thank Dr. Swati Singal and Dr. Shelja Sharma, Sharda University, for their guidance.
*AI-use disclosure:* An AI coding assistant (Anthropic Claude) was used to help write and debug parts of the
software and evaluation scripts, to draft parts of the documentation, and to edit the language of this paper. The
authors designed the system and the experiments, ran every experiment, checked all text, code and results, and take
full responsibility for the content.
<!-- Team: confirm this matches how you used AI tools (add any others, e.g. ChatGPT for language editing). -->

## References

[1] B. R. Haleritti *et al.*, "Detecting UPI fraud using machine learning techniques in Python," in *Proc. 9th Int.
Conf. Computational Systems and Information Technology for Sustainable Solutions (CSITSS)*, 2025, pp. 1–6, doi: 10.1109/CSITSS67709.2025.11294345.

[2] K. Ayuti and G. Manerkar, "Machine learning-driven detection of UPI fraudulent activities," in *Proc. Global
Conf. Information Technology and Communication Networks (GITCON)*, Belagavi, 2025, pp. 1–4, doi: 10.1109/GITCON65266.2025.11376733.

[3] M. Anjali, M. Ajay, M. Saiteja and B. O. Yadav, "PaySafe AI: Intelligent fraud detection for UPI transactions
using machine learning," in *Proc. Int. Conf. Intelligent Computing and Control Systems (ICICCS)*, 2025, pp. 1557–1563, doi: 10.1109/ICICCS65191.2025.10985175.

[4] A. S. Mandlik *et al.*, "AI-driven real-time threat detection for UPI transactions," in *Proc. Int. Conf.
Applications of Machine Intelligence and Data Analytics (ICAMIDA)*, 2025, pp. 1–3, doi: 10.1109/ICAMIDA64673.2025.11209290.

[5] V. Kamra, V. Varshney and S. Yadav, "A novice approach for UPI fraud detection by using machine learning
techniques," in *Proc. IEEE 7th Int. Conf. Computing, Communication and Automation (ICCCA)*, 2025, pp. 1–6, doi: 10.1109/ICCCA66364.2025.11325722.

[6] C. Sasikala Chinnasami *et al.*, "A parallel hybrid learning framework for detecting fraud in UPI transactions,"
in *Proc. 5th Int. Conf. Sentiment Analysis and Deep Learning (ICSADL)*, 2026, pp. 1–11, doi: 10.1109/ICSADL67539.2026.11452080.

[7] A. Karpaga Selvi, M. Pavithra and J. Sindhuja, "Enhancing UPI fraud detection accuracy using isolation forest: A
novel machine learning approach," in *Proc. Int. Conf. Emerging Technologies in Engineering Applications (ICETEA)*,
2025, pp. 1–5, doi: 10.1109/ICETEA64585.2025.11099839.

[8] Ebnezer, S. Subalya, S. Mohan and T. Jansi Rani, "AI-powered fraud detection in UPI and digital wallet
transactions using deep learning models," in *Proc. IEEE 5th Int. Conf. ICT in Business Industry & Government
(ICTBIG)*, 2025, pp. 1–6, doi: 10.1109/ICTBIG68706.2025.11323826.

[9] S. Alam, "A hybrid GRU-MLP approach for UPI fraud detection in enhancing digital payment security," in *Proc.
IEEE 9th Int. Conf. Software Engineering & Computer Systems (ICSECS)*, 2025, pp. 276–281, doi: 10.1109/ICSECS65227.2025.11279260.

[10] S. Bharath *et al.*, "HMLM: An intelligent artificial intelligence assisted strategy to identify UPI frauds
based on hybrid Markov learning methodology," in *Proc. Int. Conf. Innovative Computing, Intelligent Communication
and Smart Electrical Systems (ICSES)*, 2024, pp. 1–6, doi: 10.1109/ICSES63760.2024.10910549.

[11] A. Negi, Deepak, M. Taneja, N. Tyagi and Y. Aggarwal, "A comprehensive survey on machine learning techniques
for UPI and telecommunication fraud detection," *Int. J. Engineering Research & Technology (IJERT)*, vol. 14, no.
11, Nov. 2025.


[12] N. Chhaparia, R. Ajay, K. Makhija *et al.*, "Real time UPI fraud detection using GNNs," in *Proc. IEEE Pune
Section Int. Conf. (PuneCon)*, 2025, pp. 1–6, doi: 10.1109/PUNECON67554.2025.11379772.

[13] W. L. Hamilton, R. Ying and J. Leskovec, "Inductive representation learning on large graphs," in *Advances in
Neural Information Processing Systems (NeurIPS)*, 2017, vol. 30, pp. 1024–1034.

[14] F. Almalki and M. Masud, "Financial fraud detection using explainable AI and stacking ensemble methods,"
arXiv:2505.10050, 2025, doi: 10.48550/arXiv.2505.10050.

[15] S. J. Chavakula *et al.*, "Explainable AI (XAI) using SHAP and LIME for financial fraud detection and credit
scoring," in *Proc. Int. Conf. Advanced Computing Technologies (ICoACT)*, 2025, pp. 1–8, doi: 10.1109/ICOACT63339.2025.11005238.

[16] M. G. Kibriya *et al.*, "Explainable AI (XAI) transparency for financial fraud detection," in *Proc. Int. Conf.
Quantum Photonics, Artificial Intelligence, and Networking (QPAIN)*, Rangpur, 2025, pp. 1–6, doi: 10.1109/QPAIN66474.2025.11172108.

[17] V. Raj Kumar, B. Ragul and M. Iswarya, "A holistic framework for realtime UPI fraud detection: Balancing
performance, latency, and privacy with FL and XAI," in *Proc. Int. Conf. Intelligent and Innovative Technologies in
Computing, Electrical and Electronics (IITCEE)*, 2026, pp. 1–6, doi: 10.1109/IITCEE67948.2026.11394164.

[18] R. Ashok Kumar, P. A. Siddiq, S. Ishrat *et al.*, "AI-driven detection mechanism for UPI fraud and QR code
tampering," in *Proc. 6th Int. Conf. Intelligent Communication Technologies and Virtual Mobile Networks (ICICV)*,
2025, pp. 877–883, doi: 10.1109/ICICV64824.2025.11085656.

[19] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf.
Knowledge Discovery and Data Mining*, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.

[20] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural
Information Processing Systems (NeurIPS)*, 2017, vol. 30, pp. 4765–4774.

[21] S. M. Lundberg *et al.*, "From local explanations to global understanding with explainable AI for trees,"
*Nature Machine Intelligence*, vol. 2, pp. 56–67, 2020, doi: 10.1038/s42256-019-0138-9.

[22] B. Zadrozny and C. Elkan, "Transforming classifier scores into accurate multiclass probability estimates," in
*Proc. 8th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2002, pp. 694–699, doi: 10.1145/775047.775151.

[23] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating
binary classifiers on imbalanced datasets," *PLoS ONE*, vol. 10, no. 3, e0118432, 2015, doi: 10.1371/journal.pone.0118432.

<!-- Pages and DOIs checked against Crossref on 11 Dec 2026 (exact title match for [1]-[10], [12], [15]-[19], [21]-[23]).
[11] (IJERT) has no DOI in Crossref; add its page numbers from the PDF. [13], [20]: NeurIPS proceedings have no DOI. -->

---

## Not in the 6-page version (keep for the thesis / an appendix)

Estimated length of the draft above: about 3,300 words, 3 tables and 3 figures, i.e. close to 6 IEEE pages. Left out:

- Per-scenario recall tables (`docs/v3/results.md` section 4, `v3/results_gnn.md`) and the imbalance study (no
  weighting / class weight / SMOTE).
- GraphSAGE tuning (`v3/results_gnn_tuning.md`) and the structure-only GraphSAGE variant beyond one number.
- Edge-importance quality (hit@5, fidelity; `v3/results_explanation_quality.md`) and the full Experiment F table
  (broad ground truth, validation days).
- Precision@k table (Experiment E) beyond the top-100 sentence.
- Drift monitoring and the retraining Experiment H (`v3/results_retrain.md`, `images/retrain_weekly.png`).
- Robustness study (v2, `docs/results_robustness.md`), single-rule check and random-split numbers beyond one line.
- Stage-by-stage latency table, Poisson arrival-rate test, replay cache sizes (`docs/results_latency.md`,
  `v3/results_replay_fusion.md`), graph-evidence speed-up 45.6 → 1.08 ms (`docs/results_graph_speed.md`).
- SMS parser accuracy (gold / holdout / blind sets; on a blind set of 30 new formats all five fields were
  right on 0.50 of SMS, amount / VPA / link on 1.00; `docs/results_parser.md` 1c) and the seed_2500 per-scenario table.
- Example graph figures (`images/example_graph.png`, `evidence_importance.png`), SHAP plots, dashboard screenshots,
  the Hindi advice and fail-open screenshots (`app_qr_hindi.png`, `app_fail_open.png`).
- Advice playbook details and the dashboard pages.
