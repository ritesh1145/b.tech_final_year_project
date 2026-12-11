# Explainable Graph-Based UPI Fraud Detection and Risk Advisory

**Pareekshit Singh^{1}, Aditi Yadav^{2}, Ritesh Singh^{3}, Swati Singal^{4}, Shelja Sharma^{5}**
*Department of Computer Science & Engineering, Sharda School of Computing Science & Engineering*
*Sharda University, Greater Noida, Uttar Pradesh 201310, India*
@EMAILS@

***Abstract*—Most fraud on India's Unified Payments Interface has been authorised by the victim, who was tricked by a fake collect request, an SMS message or a phone call. Existing detectors scored a transaction only after it had settled and gave no reason for the score. This study has built an explainable risk advisory that scored a payment before the UPI PIN was entered. A gradient-boosted tree model trained on leakage-free transaction, user-history and graph features was fused with a GraphSAGE network trained on daily graph snapshots. Each score was explained with TreeSHAP reasons and an evidence subgraph, one of nine fraud types was named, and stage-aware advice was given in English and Hindi. A behavioural simulator produced 30,000 transactions over 180 days with 2% label noise, so that no single rule could separate fraud from normal payments. Under a time-ordered split over five seeds, history and graph features raised PR-AUC from 0.636 to 0.753, and GraphSAGE fusion raised it to 0.763. The pre-payment model, which needed no SMS, reached 0.713, and 0.722 when it was fused with the live graph score. The live feature store reproduced the training features exactly, a check took 9.4 ms at the 95th percentile, and four server processes served 100 simulated phone users at a 95th-percentile latency of 43 ms. An Android client checked UPI links, QR codes and collect requests before payment.**

***Keywords*—Explainable AI, fraud detection, graph neural networks, GraphSAGE, pre-payment risk advisory, SHAP, temporal validation, Unified Payments Interface**

## I. Introduction

The Unified Payments Interface (UPI) has become India's largest platform for retail digital payments [1]. Its speed and ease of use have also made it attractive to fraudsters. Most UPI frauds have been identified as authorised push-payment frauds. In such a fraud, a genuine user is persuaded to approve a payment. The trigger may be a fake collect request, an SMS that claims a KYC update or a blocked account, a call that appears to come from a bank, a swapped QR code or a fake investment offer. The money is then moved through a chain of mule accounts. Because the user approves the payment and it settles within seconds, there is no stolen credential or unusual device to detect, and a warning is useful only if it arrives before the PIN is entered.

A review of 20 recent studies on UPI and digital-payment fraud [2] found that no study had used documented UPI data or a time-ordered validation split. Only one study reported inference latency [3], and only one evaluated the explanations themselves [4]. Accuracies of 95% or more were common [5]-[8], often without class-sensitive measures and on random splits of proxy, synthetic or undocumented data. Detection of UPI mule networks had been explored only on non-UPI simulator data [9].

This study was guided by one research question. Can a hybrid of transaction-level machine learning and temporal graph learning detect and explain UPI fraud before the payment, within a real-time budget? The contributions of this work are listed below.

1. A pre-payment advisory scoring QR, link, collect-request and typed payments before the PIN, served from a live feature store whose features were shown to match the offline training features exactly.
2. A leakage-free hybrid detector fusing XGBoost over transaction, history and graph features with a GraphSAGE network trained on daily graph snapshots, with an ablation of each information source.
3. Explanations through TreeSHAP sentences, an evidence subgraph, edge saliency, nine fraud types and bilingual stage-aware advice, with measured stability and edge-importance precision.
4. A behavioural UPI simulator with connected fraud events, hard negatives and label noise, together with a load-tested service and an Android client.

After the related work in Section II, the dataset has been described in Section III and the method in Section IV. The experimental setup was given in Section V, the results and discussion in Section VI, the limitations in Section VII and the conclusion in Section VIII.

## II. Related Work

### A. Conventional Machine Learning Detectors

Work on card fraud showed that fraud detection was highly imbalanced and non-stationary, so its evaluation had to respect time and class balance [10]. Recent UPI studies have used decision trees, random forests, SVMs and voting ensembles [5], [6], reinforcement learning with gradient boosting [7], recurrent networks [8] and stacked gradient-boosting ensembles [11], mostly on Kaggle, synthetic or card datasets [12]. Test sets ranged from 10,000 transactions in Mandlik et al. [13] to much smaller samples, and only Raj Kumar et al. [3] reported inference latency. The review in [2] found that tree ensembles such as XGBoost [14] remained the strongest and cheapest baselines.

### B. Graph-Based Fraud Detection

Fraud rings and mule accounts have been relational by nature, which motivated graph approaches. Weber et al. applied graph convolutional networks to anti-money laundering in Bitcoin [15], Dou et al. addressed camouflaged fraudsters [16], and PC-GNN handled class imbalance in graph fraud detection [17]. Payment graphs kept growing with new users and payees, so GraphSAGE [18], which learned inductive node embeddings by sampling and aggregating neighbours, was well suited to them. The only UPI-oriented GNN study [9] combined GNN embeddings with gradient boosting on the PaySim simulator [19] but did not use a temporal protocol.

### C. Explainable Fraud Detection

SHAP [20] and LIME [21] have been the most widely used post-hoc explainers in fraud work [4], [11], [22], and TreeSHAP [23] computed exact Shapley values for tree ensembles in polynomial time. Explanations were rarely tested for stability, and none of the reviewed systems turned them into advice that a payer could use before paying [2]. Synthetic generators such as PaySim [19] and the Bank Account Fraud suite [24] have shown that simulated data can support methodological research when the assumptions behind it are documented.

## III. Dataset Construction

### A. Behavioural UPI Simulator

No public dataset had linked UPI SMS text, user behaviour and a network of people and devices, so a simulator was built that models people over time rather than independent rows. Every simulated user was given a home device, regular payees, a typical spending range and usual hours. Fraud was injected as connected events, for example several victims paying the same mule account, several accounts driven from one device, or a small test debit followed by a drain. Each transaction carried a timestamp, the payer and payee UPI ids, the amount, a sender header, the UPI app and the SMS that the payer would receive.

Two datasets were generated. Dataset v2 contained 15,000 transactions of 400 users over 90 days with a fraud rate of 10.1%. Dataset v3 was enlarged to 30,000 transactions of 1,000 users over 180 days and covered all nine fraud types of Table I. It also contained 19 mule rings, whose collectors forwarded 85-98% of the received money within minutes, and hard negatives such as refunds, salary credits, family fan-out, genuine collect requests, shops paid through personal UPI ids and genuine payees with suspicious-looking names such as nsdl.kyc@sbi. With 2% of the labels flipped at random, the stored fraud rate of v3 was 7.4%.

**TABLE I. Fraud types and simulated behaviour in v3**

| Type | Name | Simulated behaviour |
|---|---|---|
| C1 | Collect-request scam | "Enter PIN to receive" request from a mule |
| C2 | Fake payment proof | Fake credit SMS, then "return the extra" |
| C3 | Phishing / KYC | Blocked-account SMS with a link or number |
| C4 | Impersonation | One ordinary-looking payment to a mule |
| C5 | QR swap | Shop customers pay a personal UPI id |
| C6 | Account takeover | Burst of debits or one device, many accounts |
| C7 | Investment scam | Small credits back, then growing payments |
| C8 | Mule network | Fan-in to a collector that forwards money |
| C9 | High-value anomaly | Small probe debit, then a large drain |

### B. Difficulty Checks

Models could not be compared fairly on a dataset that a single rule already solved. On v2, the rule "payee name contains a scam word" reached an F1-score of 0.605. On v3, only about 5% of mule accounts had such names, and the best single rule, "sender is not a registered bank header", reached only 0.222. A payee blacklist built from fraud seen in the training period achieved a precision of 0.034 on the v3 test period, because mule accounts were active for only 8-20 days.

## IV. Proposed Method

The architecture of the proposed system is shown in Fig. 1. The input layer received three sources, namely the payment intent, the transaction SMS and the transaction stream. In the processing layer, the payment details were read, the SMS was parsed for amount, link, urgency and type, a Redis feature store kept the live history and graph counters, and a temporal graph was built from daily snapshots without same-day edges. Calibrated XGBoost models for the pre-payment, SMS-only and full-context cases computed the risk, and a GraphSAGE network produced node embeddings and edge importance that were fused with the XGBoost score. In the explanation layer, SHAP values were turned into sentences, an evidence subgraph was drawn, the fraud type was named and stage-aware advice was chosen in English and Hindi. The output layer showed the risk card before the PIN, stored each check with hashed ids and sent alerts to a dashboard.

![Fig. 1](@REPO@/docs/paper/figures/fig1_architecture.png)

*Fig. 1. System architecture of the proposed fraud advisory.*

### A. Leakage-Free Features

A transaction was written as x = (u, v, d, a, t, m), that is payer, payee, device, amount, time and message. Features were computed by replaying the transactions in time order and reading each state before updating it, so a feature at time t used only events before t. Group A with 22 features described the amount, the hour, the night flag, a link or phone number, the urgency level, PIN, request and refund wording, the payee name, the sender-header type and the app. Group B with 6 features described the payer's history, namely the amount against the payer's mean and maximum, the hours since the last payment, the payments in 24 h, the number of distinct payees and the deviation from the usual hour. Group C held 8 graph features in v2 and 9 in v3, such as the number of distinct payers of the payee overall and in 24 h, the payee's payments in the last hour, whether the payee or the payer-payee pair was new, the number of users per device and, in v3 only, the money that the payee had forwarded within 24 h.

### B. Risk Models

A full-context model was trained on all groups A+B+C of completed transactions. A text-only model used 10 features of a pasted SMS, and a pre-payment model used only what was known before paying, namely 26 features in v2 and 31 in v3 covering amount, time, app, payee name, payment channel and the live B and C features. The XGBoost settings were tuned on validation PR-AUC, and a setting was adopted only if its gain exceeded one standard deviation across seeds. The class weight was set to the class ratio. Pre-payment scores were calibrated with isotonic regression [25] on the validation days. The High threshold was the score at which validation precision reached 0.8, and the Medium threshold kept validation recall at 0.9, capped so that at most 10% of payments were Medium or higher.

### C. Temporal GraphSAGE and Fusion

Nodes were users, UPI ids and devices, and edges were payments and device use. In v3, a user was also linked to the user's own UPI id, so money forwarded by a mule formed a two-hop path. A transaction on day d was scored on the snapshot of edges from earlier days only, and the network never saw labels in the graph. Two SAGEConv layers with 64 hidden units, built with PyTorch Geometric [26], embedded the payer, payee and device, and their concatenation passed through a two-layer head with dropout 0.2. The network was trained with Adam at a learning rate of 0.005 for 40 epochs. Its probability was fused with the XGBoost score by the weighted average in Eq. (1), whose weight w was chosen on the validation days.

$$s = w·p_XGB + (1 − w)·p_GNN (1)$$

### D. Explanations, Fraud Type and Advice

Each score was explained with TreeSHAP [23], which gave the exact additive contribution of every feature in log-odds. The top contributions were written as sentences such as "Different people who paid this payee in 24 h: 6" or "7.8x your usual amount". An evidence subgraph showed the earlier payers of the payee and other accounts on the same device, and gradient saliency [27] on the edge masks of the GraphSAGE computation graph ranked the edges that drove the graph score. For Medium or higher risk, the fraud type was named in three stages. An exact rule was applied first, for example a collect request that asked for a PIN was labelled C1. Otherwise an XGBoost multi-class classifier trained on fraud rows was used when its top probability was at least 0.5. Otherwise SHAP decided between C8 for graph-driven and C9 for amount-driven scores. A playbook mapped the type and stage to advice in English and Hindi. After a payment, recovery steps such as the 1930 helpline, the national cyber-crime portal and the bank were listed first, and a High score was shown as Critical.

### E. Real-Time Serving, Privacy and Android Client

The service was built with FastAPI. For the pre-payment check, the B and C features were kept in a Redis feature store, indexed by salted hashes of the user, payee and device ids. Per user it held the count, mean, maximum and last payment time, together with rolling 24 h windows and the sets of distinct payees, payers and device users, and it was read before and updated after every check. GraphSAGE embeddings of the current day were computed once and cached, so a check needed only the scoring head. When the graph score was missing or slower than 50 ms, the check fell back to XGBoost alone. Edge importance was computed only when an analyst opened the graph view, because it was the slowest step. Every check was stored with its features, SHAP values, advice and model version for retraining, the SMS text was deleted after seven days, and the payee reputation r of Eq. (2) was updated from user reports and shown in later checks. Checks and feedback were kept in MongoDB, and each check was linked to a signed-in account. Passwords were stored only as Argon2id hashes and session tokens only as SHA-256 hashes, and role checks let a user see only their own checks while analysts saw all of them.

$$r = 1 − 0.15·n_report − 0.35·n_confirmed (2)$$

An Android client in Kotlin opened the check screen when a upi://pay link or UPI QR code was used, and it also checked bank SMS and collect-request notifications in the background. If no answer arrived within 1.5 s, the client showed that the payment could not be verified and let the user continue, so the service could never block a payment. The same React dashboard was served by the backend and opened inside the app.

## V. Experimental Setup

All splits were made in time order, as recommended in [2]. The first two-thirds of the days were used for training, the next sixth for validation and the last sixth for testing. For v2, days 0-59, 60-74 and 75-89 gave a test set of 2,419 transactions with 9.0% fraud. For v3, days 0-119, 120-149 and 150-179 gave a test set of 4,998 transactions with 7.5% fraud. Every threshold, fusion weight and calibration was fitted on the validation days and then frozen. As fraud was rare in both datasets, PR-AUC was used as the main metric [28], and precision, recall and F1 at the frozen threshold were also reported. All results are means over seeds 42-46. Logistic regression, random forest and LightGBM on the same features served as baselines. Latency and load were measured on a 4-core Intel laptop with Windows 11 and Python 3.12, and the load generator Locust ran on the same machine.

## VI. Results and Discussion

### A. Model Comparison and Feature Ablation

Table II and Fig. 2 have shown that every information source was useful. On v3, the payer's history added 0.066 PR-AUC to the SMS-only features and the graph features added another 0.051, while on v2 the gains were 0.047 and 0.018. Tree ensembles clearly outperformed logistic regression, and XGBoost, random forest and LightGBM stayed within 0.015 of each other, so XGBoost was kept because TreeSHAP explained it exactly and quickly. The lower scores on v3 were expected, because 96 of its 4,998 test labels had been flipped. Class weighting, no weighting and SMOTE [29] gave PR-AUC values of 0.993, 0.993 and 0.990 on v2, and SMOTE was clearly worse on v3 with 0.722 against 0.753.

**TABLE II. Test results on both datasets, mean of 5 seeds**

| Model / features | v2 PR-AUC | v2 F1 | v3 PR-AUC | v3 F1 |
|---|---|---|---|---|
| Logistic regression (A+B+C) | 0.956 | 0.857 | 0.671 | 0.653 |
| Random forest (A+B+C) | 0.988 | 0.960 | 0.744 | 0.766 |
| LightGBM (A+B+C) | 0.994 | 0.964 | 0.738 | 0.759 |
| XGBoost, A (SMS only) | 0.928 | 0.856 | 0.636 | 0.629 |
| XGBoost, A+B (+history) | 0.975 | 0.912 | 0.702 | 0.696 |
| XGBoost, A+B+C (+graph) | 0.993 | 0.961 | 0.753 | 0.759 |
| GraphSAGE alone | 0.873 | 0.758 | 0.688 | 0.690 |
| XGBoost A+B + GraphSAGE | 0.986 | 0.931 | 0.753 | 0.759 |
| XGBoost A+B+C + GraphSAGE | 0.993 | 0.961 | 0.763 | 0.777 |

![Fig. 2](@REPO@/docs/paper/figures/fig2_prauc.png)

*Fig. 2. Test PR-AUC by feature set on v2 and v3, mean of five seeds.*

### B. Graph Learning

From graph structure alone, without amount and time attributes, GraphSAGE reached a PR-AUC of 0.624 on v3. Fused with the XGBoost A+B model, it raised PR-AUC from 0.702 to 0.753, the same value that the hand-crafted graph features gave, which showed that the learned multi-hop structure carried the same information. On top of the hand-crafted graph features it added another 0.010 on v3 with w = 0.80, whereas on v2, where there were no mule rings, validation chose w = 1.00 and the fusion changed nothing.

Fig. 3 has broken the v3 recall down by fraud pattern. History mattered most for patterns that looked normal in a single SMS, for instance rapid bursts rose from 0.03 to 0.53 and probe-then-drain from 0.69 to 0.92. Graph features then lifted shared-device rings from 0.72 to 0.99, mule forwarding from 0.88 to 0.94 and rapid bursts further to 0.73. Patterns built from one ordinary-looking payment stayed difficult, as impersonation reached 0.53 and QR swaps only 0.28.

![Fig. 3](@REPO@/docs/paper/figures/fig3_recall.png)

*Fig. 3. Recall per fraud pattern on the v3 test period, mean of five seeds; the number of test cases is given in brackets.*

### C. Pre-Payment Check

Table III has compared the pre-payment model with the full model on the same payments. Checking before the SMS existed cost 0.019 PR-AUC on v2 and 0.025 on v3. Without the alert cap, the recall rule alone would have put 76.2% of v3 payments at Medium or higher; with the cap, 10.7% were flagged at a recall of 0.720. Fused with the live GraphSAGE score at w = 0.7, the deployed v3 model rose from 0.706 to 0.722 PR-AUC, and its top 100 alerts all were fraud. When every v3 test payment was replayed through the real API in time order, all 4,496 checks used the fused score and matched the offline model exactly. The features read from Redis matched the offline features in all 450,000 values, also on a real Redis server, where one feature read took 1.1 ms at the 95th percentile.

**TABLE III. Pre-payment model versus full model on the same payments**

| Metric | v2 | v3 |
|---|---|---|
| Pre-payment PR-AUC, no SMS | 0.973 | 0.713 |
| Pre-payment fused with live GraphSAGE | 0.971 | 0.722 |
| Full A+B+C model PR-AUC | 0.992 | 0.738 |
| Recall / precision at High | 0.978 / 0.822 | 0.666 / 0.766 |
| Share of checks Medium or higher | 9.4% | 10.7% |
| Feature mismatches, API vs offline | 0 of 210,000 | 0 of 450,000 |

### D. Explanation Quality

As Table IV has shown, the TreeSHAP values added up to the model output within 10^{-5}. Across retrained seeds the top-three reasons largely agreed, and when amounts were changed by ±5% the risk band of the full model changed for only 1.08% of flagged checks against 10.88% for the text-only model, so the context-aware model was far less sensitive to the amount. Context also improved fraud typing on all nine v3 types, with a macro-F1 of 0.938 against 0.612 from text alone. For graph explanations, the top three neighbours ranked by edge saliency had a precision of 0.683 on 21 v3 ring transactions over five seeds, against 0.342 for a random ranking. The precision was 1.000 for forwarding hops but only 0.333 for victims' payments into a ring, whose collector had hundreds of unrelated earlier payers. Fig. 4 has shown the SHAP reasons for one impersonation payment, and Fig. 5 the check screen of the Android client on a real phone.

**TABLE IV. Explanation and fraud-type quality**

| Measure | Text model | Full model |
|---|---|---|
| Max \|base + ΣSHAP − log-odds\| | 6.7e-6 | 8.6e-6 |
| Top-1 reason same across 5 seeds | 0.902 | 0.839 |
| Top-3 reasons Jaccard across seeds | 0.844 | 0.863 |
| Top-3 Jaccard, amounts ±5% | 0.926 | 0.987 |
| Risk band changed, amounts ±5% | 10.88% | 1.08% |
| Fraud-type macro-F1, v2 / v3 | 0.711 / 0.612 | 0.977 / 0.938 |

![Fig. 4](@REPO@/docs/paper/figures/fig4_shap.png)

*Fig. 4. SHAP reasons for an impersonation (C4) payment scored High by the full-context model.*

![Fig. 5](@REPO@/docs/images/phone_link_high.png)

*Fig. 5. Check screen of the Android client on a real phone for a payment link to a mule account, shown before the PIN.*

### E. Latency and Load

One check at a time, a pre-payment check took 9.4 ms at the 95th percentile as measured by the API, and 15.1 ms summed over all stages including storage. The live GraphSAGE score and fusion added only 0.7 ms. Edge importance took 322 ms on the first request for a transaction and 2.0 ms once cached, and it was never on the payment path. In a Locust test where each simulated phone sent a check every one to two seconds, one server process kept the 95th-percentile latency at 29 ms for 10 users and 190 ms for 50 users. At 100 users it saturated at 41 checks per second, and 27.7% of checks would have exceeded the client's 1.5 s limit. Four processes served 100 users at 71 ms with in-memory stores and 43 ms with real MongoDB and Redis servers, with no errors and no check over the limit. When the processor was saturated, the graph score exceeded its budget and the check fell back to XGBoost alone instead of slowing down.

### F. Discussion

Three observations followed from these results. First, every added source of evidence, namely the payer's history, the hand-crafted graph features and the learned graph embedding, improved PR-AUC, and the gains were larger on the harder v3 data. Second, the explanations revealed weaknesses that the scores alone would have hidden. A real bank SMS, unlike those of the simulator, was scored Medium by the text-only model, and its SHAP reasons showed that the score came from the message length and format rather than from evidence of fraud. This was one reason why the pre-payment model did not use SMS text. Third, checking a payment before any SMS existed proved practical, since the pre-payment model lost little accuracy and answered far within the latency budget.

## VII. Limitations

The following limitations, mostly concerning the data and the test environment, should be kept in mind when reading the results.

1. Synthetic data. The fraud patterns followed published typologies and our assumptions, not real UPI records, and the SMS-only model did not transfer to SMS from another generator, with a PR-AUC of 0.654. A later SMS checker trained on message-level labels and a broader set of bank formats flagged 2.9% of safe SMS on that set, against 66.6% before, but it was evaluated only on generated messages.
2. Relative rather than absolute results. The scores were not production estimates, and the claim concerned the gain from history, graph features and GraphSAGE.
3. Parser coverage. On a blind set of 30 SMS in new formats, the SMS parser extracted amount, payee and link correctly in every case but all five fields only in half of them.
4. Partial field test. On a real phone only the foreground checks were tested, while background SMS and collect-request warnings were tested on an emulator.
5. No user study. The explanations were tested for stability but not with real users, and the retraining loop could not show a benefit on the stationary simulated stream.

## VIII. Conclusion and Future Scope

This paper has presented a pre-payment advisory for UPI that scored a payment before the PIN was entered, explained the score in plain language with graph evidence, named the fraud type and gave bilingual advice. Under a strictly time-ordered protocol over five seeds, history and graph features raised PR-AUC on v3 from 0.636 to 0.753, GraphSAGE fusion raised it to 0.763, and the pre-payment check reached 0.722 without any SMS while answering in 9.4 ms at the 95th percentile. Future work will evaluate the system on documented UPI data from partner institutions, study the explanations with real users, add signed graph attributions, test on drifting data and carry out a field trial of the Android client.

## References

[1] National Payments Corporation of India, "UPI product statistics," NPCI. [Online]. Available: https://www.npci.org.in/what-we-do/upi/product-statistics (accessed Dec. 7, 2026).

[2] P. Singh, A. Yadav, R. Singh, S. Singal, and S. Sharma, "A structured comparative review of machine learning and explainable AI techniques for UPI fraud detection," Sharda Univ., Greater Noida, India, manuscript, 2026.

[3] V. Raj Kumar, B. Ragul, and M. Iswarya, "A holistic framework for realtime UPI fraud detection: Balancing performance, latency, and privacy with FL and XAI," in *Proc. 2026 Int. Conf. Intelligent and Innovative Technologies in Computing, Electrical and Electronics (IITCEE)*, 2026, pp. 1–6, doi: 10.1109/IITCEE67948.2026.11394164.

[4] M. G. Kibriya, N. Masud, M. T. I. Sourav, and A. Sobhan, "Explainable AI (XAI) transparency for financial fraud detection," in *Proc. 2025 Int. Conf. Quantum Photonics, Artificial Intelligence, and Networking (QPAIN)*, Rangpur, Bangladesh, 2025, pp. 1–6, doi: 10.1109/QPAIN66474.2025.11172108.

[5] S. Sandhya, J. Granty Regina Elwin, A. Absalom, M. Darwin, D. Martin Yokesh, and G. Gokulnath, "Machine learning for safeguarding of UPI scams," in *Proc. 2025 9th Int. Conf. Electronics, Communication and Aerospace Technology (ICECA)*, 2025, doi: 10.1109/ICECA66444.2025.11382706.

[6] V. Kamra and V. Varshney, "A novice approach for UPI fraud detection by using machine learning techniques," in *Proc. 2025 IEEE 7th Int. Conf. Computing, Communication and Automation (ICCCA)*, 2025, pp. 1–6, doi: 10.1109/ICCCA66364.2025.11325722.

[7] N. Dhinagaran, J. Syed Raffi Ahamed, and A. B. Hajira Be, "Smart UPI fraud detect: UPI fraud detection using machine learning," *Int. J. Creative and Open Research in Engineering and Management*, vol. 2, no. 6, Jun. 2026, doi: 10.55041/ijcope.v2i6.172.

[8] S. Alam, "A hybrid GRU-MLP approach for UPI fraud detection in enhancing digital payment security," in *Proc. 2025 IEEE 9th Int. Conf. Software Engineering & Computer Systems (ICSECS)*, 2025, pp. 276–281, doi: 10.1109/ICSECS65227.2025.11279260.

[9] N. Chhaparia, R. Ajay, K. Makhija, K. Rathor, and H. D. Vankayalapati, "Real time UPI fraud detection using GNNs," in *Proc. 2025 IEEE Pune Section Int. Conf. (PuneCon)*, Pune, India, 2025, pp. 1–6, doi: 10.1109/PUNECON67554.2025.11379772.

[10] A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, and G. Bontempi, "Credit card fraud detection: A realistic modeling and a novel learning strategy," *IEEE Trans. Neural Netw. Learn. Syst.*, vol. 29, no. 8, pp. 3784–3797, Aug. 2018.

[11] F. Almalki and M. Masud, "Financial fraud detection using explainable AI and stacking ensemble methods," arXiv:2505.10050, May 2025.

[12] A. A. Almazroi and N. Ayub, "Online payment fraud detection model using machine learning techniques," *IEEE Access*, vol. 11, pp. 137188–137203, 2023, doi: 10.1109/ACCESS.2023.3339226.

[13] A. S. Mandlik, M. S. Ganeshpure, C. N. Kadadas, L. Korra, J. U. Kidav, and M. A. Lavadkar, "AI-driven real-time threat detection for UPI transactions," in *Proc. 2025 Int. Conf. Applications of Machine Intelligence and Data Analytics (ICAMIDA)*, 2025, pp. 1–3, doi: 10.1109/ICAMIDA64673.2025.11209290.

[14] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.

[15] M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson, and C. E. Leiserson, "Anti-money laundering in Bitcoin: Experimenting with graph convolutional networks for financial forensics," in *KDD Workshop on Anomaly Detection in Finance*, 2019, arXiv:1908.02591.

[16] Y. Dou, Z. Liu, L. Sun, Y. Deng, H. Peng, and P. S. Yu, "Enhancing graph neural network-based fraud detectors against camouflaged fraudsters," in *Proc. 29th ACM Int. Conf. Information and Knowledge Management (CIKM)*, 2020, pp. 315–324.

[17] Y. Liu, X. Ao, Z. Qin, J. Chi, J. Feng, H. Yang, and Q. He, "Pick and choose: A GNN-based imbalanced learning approach for fraud detection," in *Proc. Web Conf. (WWW)*, 2021, pp. 3168–3177.

[18] W. L. Hamilton, R. Ying, and J. Leskovec, "Inductive representation learning on large graphs," in *Proc. 31st Int. Conf. Neural Information Processing Systems (NeurIPS)*, 2017, pp. 1024–1034.

[19] E. A. Lopez-Rojas, A. Elmir, and S. Axelsson, "PaySim: A financial mobile money simulator for fraud detection," in *Proc. 28th European Modeling and Simulation Symp. (EMSS)*, Larnaca, Cyprus, 2016, pp. 249–255.

[20] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Proc. 31st Int. Conf. Neural Information Processing Systems (NeurIPS)*, 2017, pp. 4765–4774.

[21] M. T. Ribeiro, S. Singh, and C. Guestrin, "'Why should I trust you?': Explaining the predictions of any classifier," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 1135–1144, doi: 10.1145/2939672.2939778.

[22] J. S. M. Vannan, R. Somaskandan, I. R. Sheeba, J. S. Harsha, G. Nandhini, and A. P. Sajay, "FinGuard Pro: Explainable AI for financial fraud detection and anti-financial crime compliance," in *Proc. 2025 4th Int. Conf. Applied Artificial Intelligence and Computing (ICAAIC)*, 2025, doi: 10.1109/ICAAIC64647.2025.11330750.

[23] S. M. Lundberg, G. Erion, H. Chen, A. DeGrave, J. M. Prutkin, B. Nair, R. Katz, J. Himmelfarb, N. Bansal, and S.-I. Lee, "From local explanations to global understanding with explainable AI for trees," *Nature Mach. Intell.*, vol. 2, no. 1, pp. 56–67, 2020, doi: 10.1038/s42256-019-0138-9.

[24] S. Jesus, J. Pombal, D. Alves, A. Cruz, P. Saleiro, R. P. Ribeiro, J. Gama, and P. Bizarro, "Turning the tables: Biased, imbalanced, dynamic tabular datasets for ML evaluation," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 35, Datasets and Benchmarks Track, 2022.

[25] B. Zadrozny and C. Elkan, "Transforming classifier scores into accurate multiclass probability estimates," in *Proc. 8th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2002, pp. 694–699, doi: 10.1145/775047.775151.

[26] M. Fey and J. E. Lenssen, "Fast graph representation learning with PyTorch Geometric," in *ICLR Workshop on Representation Learning on Graphs and Manifolds*, 2019.

[27] K. Simonyan, A. Vedaldi, and A. Zisserman, "Deep inside convolutional networks: Visualising image classification models and saliency maps," arXiv:1312.6034, 2013.

[28] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLoS ONE*, vol. 10, no. 3, Art. no. e0118432, 2015, doi: 10.1371/journal.pone.0118432.

[29] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," *J. Artif. Intell. Res.*, vol. 16, pp. 321–357, 2002.
