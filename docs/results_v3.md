# Dataset v2 vs v3 - every experiment re-run on the harder data

v2 = `data/raw/upi_v2.csv` (15,000 rows, 400 users, 90 days, 10.1% fraud) - numbers from the committed `docs/results*.md`.
v3 = `data/raw/upi_v3.csv` (30,000 rows, 1,000 users, 180 days, 7.4% fraud incl. 2% label noise) - full reports in [`docs/v3/`](v3/).
Same models, same code, same split fractions (v2: test days 75-89 | v3: train 0-119, validation 120-149, test 150-179).
Mean ± std over seeds 42/43/44, threshold chosen on validation, PR-AUC is the primary metric.
Reproduce: `python ml/generate_v3.py -n 30000 --users 1000 --days 180 --seed 42 -o data/raw/upi_v3.csv`, then every
script with `UPI_CONFIG=config_v3.yaml` (order in the task sheet).

## What changed and why
The v2 data failed the guide's "too easy" test: `payee name has a scam word` alone scored F1 0.605, because 35% of mule
accounts had names like `refunddesk12@upi`. In v3 only ~5% of mules look like that and several legitimate payees do
(`flipkart.refund@axisbank`, `jiofiber.support@icici`), so that rule drops to F1 0.083 and **the best single rule in evaluate.py now scores 0.222**.
v3 also adds the missing guide types (C2 fake payment proof, C5 QR swap, C7 investment scam), real mule rings that forward money
within minutes, more hard negatives (legit credits, refunds, collect requests, family fan-out, bank short-code senders) and 2% label noise.
Scores drop a lot, as intended: XGBoost A+B+C goes from PR-AUC 0.993 to 0.736. **Most of that drop is the label noise:**
scored against the true labels (`upi_v3_noise_ids.csv`), the same seed-42 model has PR-AUC 0.936 / F1 0.894 on the test period
(0.731 / 0.758 against the stored noisy labels; 96 of the 4,998 test rows are flipped). The relative claim holds and is now
clearer: history features add +0.064 PR-AUC over SMS-only and graph features another +0.043 (v2: +0.046 and +0.018), and on
v3 GraphSAGE adds value on top of the handcrafted graph features (+0.018), which it did not on v2.

## 1. Model comparison (A+B+C) - PR-AUC / F1
| Model | v2 PR-AUC | v3 PR-AUC | v2 F1 | v3 F1 |
|---|---|---|---|---|
| LogReg | 0.956 | 0.671 | 0.857 | 0.653 |
| RandomForest | 0.988 | 0.745 | 0.959 | 0.767 |
| XGBoost | 0.993 | 0.736 | 0.961 | 0.760 |
| LightGBM | 0.994 | 0.737 | 0.964 | 0.758 |

## 2. Feature-group ablation (XGBoost) - the main claim
| Features | v2 PR-AUC | v3 PR-AUC | v2 F1 | v3 F1 |
|---|---|---|---|---|
| A (SMS only) | 0.929 | 0.629 | 0.854 | 0.630 |
| A+B (+ user history) | 0.975 (+0.046) | 0.693 (+0.064) | 0.911 | 0.700 |
| A+B+C (+ graph) | 0.993 (+0.018) | 0.736 (+0.043) | 0.961 | 0.760 |

v3 has one extra graph feature, `g_vpa_out_txn_24h` (money the payee's own account sent on in the last 24 h); v2 keeps its 8.

## 3. GraphSAGE (standalone)
| Model | v2 PR-AUC | v3 PR-AUC | v2 F1 | v3 F1 |
|---|---|---|---|---|
| GraphSAGE (graph + amount/time) | 0.876 | 0.684 | 0.758 | 0.691 |
| GraphSAGE (graph structure only) | 0.742 | 0.624 | 0.617 | 0.625 |

On v3 the graph also has an `owns` edge between a user and their own VPA, so a mule's forwarding is a 2-hop path.

## 4. Hybrid fusion (validation-chosen weight w)
| Model | v2 PR-AUC | v3 PR-AUC | v2 F1 | v3 F1 | w (v2 / v3) |
|---|---|---|---|---|---|
| XGBoost A+B | 0.974 | 0.693 | 0.917 | 0.700 | - |
| XGBoost A+B + GraphSAGE | 0.986 | 0.748 | 0.944 | 0.758 | 0.60 / 0.50 |
| XGBoost A+B+C | 0.993 | 0.736 | 0.962 | 0.760 | - |
| XGBoost A+B+C + GraphSAGE | 0.993 | **0.754** | 0.959 | **0.780** | 0.97 / 0.67 |

## 5. Fraud-type categoriser (Experiment I, macro-F1 on test-period fraud rows)
| Mode / method | v2 | v3 |
|---|---|---|
| Text-only: rules only | 0.309 | 0.294 |
| Text-only: model only | 0.733 | 0.635 |
| Text-only: combined | 0.711 | 0.621 |
| Full context: rules only | 0.413 | 0.335 |
| Full context: model only | 0.977 | 0.936 |
| Full context: combined | 0.977 | 0.928 |

v2 labels came from mapping 6 scenarios onto 6 C-types; v3 uses the generator's own `fraud_type` with all 9 types
(C2, C5, C7 are new), so v3 is the harder and more honest test. Noise-flipped rows (no true type) are excluded.

## 6. Evaluation checks
| Check | v2 | v3 |
|---|---|---|
| Best single rule (F1, must be < 0.5) | 0.605 `payee has scam word` - **fails** | 0.222 `sender not a registered header` - **passes** |
| `payee name has a scam word` | 0.605 | 0.083 |
| Payee blacklist from training fraud, test period F1 (notebook 01_eda section 6) | 0.00 | 0.034 (precision 0.019) |
| Random minus time-ordered split, PR-AUC (A+B+C) | -0.004 | -0.004 |
| XGBoost A+B+C test errors (FP / FN) | 5 / 11 | 25 / 130 |

Recall per scenario (XGBoost A+B+C, seed 42, test): mule fan-in 0.95, mule forwarding 0.95, phishing 0.98, shared-device ring 0.96,
probe-drain 1.00, fake payment proof 0.93, stealth 0.64, rapid burst 0.63, investment scam 0.40, **QR swap 0.13** (the SMS
looks exactly like paying the usual shop; only a repeated new personal payee hints at it). Full tables: [`docs/v3/results.md`](v3/results.md).

## 7. Live GraphSAGE and Experiment F (v3 only - needs scenario_id)
See [`docs/v3/results_gnn.md`](v3/results_gnn.md): edge-importance precision@3/5/10 = 0.60 / 0.50 / 0.45 against the true ring
accounts (random ranking 0.34) on 21 test-period ring transactions; per-check latency with cached embeddings 0.26 ms median, 8 ms p99.

## Acceptance (task sheet, Part C)
- [x] evaluate.py section 1: every single rule F1 < 0.5 (best 0.222)
- [x] payee blacklist from training fraud scores low on the test period (F1 0.034)
- [x] fraud rate 7.4% (5.6% true + noise); every true-fraud row has a fraud_type (0 missing); fraud and legit overlap
      (e.g. 23% of fraud vs 4% of legit at night, 82% of fraud from a registered bank header vs 97% of legit)
- [x] all scripts run without errors on v3 (`UPI_CONFIG=config_v3.yaml`)

Note on reproducibility: re-running the v2 scripts in today's environment (XGBoost 3.4.1) changes a few XGBoost numbers in the
third decimal versus the committed v2 docs (e.g. XGBoost A+B+C F1 0.961 -> 0.962). The config refactor itself is exact:
the old and the new code give byte-identical outputs on v2 in the same environment.
