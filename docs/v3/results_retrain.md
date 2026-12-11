# Experiment H - retraining loop: never vs weekly vs on drift

Script: `ml/retrain.py --experiment` with `config_v3_stream.yaml`. Data: one longer run of the v3 generator
(`python ml/generate_v3.py -n 45200 --users 1000 --days 271 --seed 7 -o data/raw/upi_v3_stream.csv`, then the usual
graph and feature scripts), 41,048 payments. The first model is trained on days 0-149
and calibrated / banded on days 150-179; then 13 weeks of new
payments arrive in time order (days 180-270, from
28 Sep 2026). Each week is scored by whatever model is live that week;
its labels (the stored, noisy labels) are known at the end of the week. Mean ± std over seeds [42, 43, 44, 45, 46] (the XGBoost seed;
the data stream is the same for every seed).

The loop retrains the XGBoost pre-payment model (`xgb_precheck` format, scored without the GraphSAGE fusion, so
the weeks are compared on the XGBoost score alone). In the API a promoted model no longer matches
`fusion_precheck.joblib` (fitted for a fixed XGBoost version), so `/api/precheck` uses that model alone until
`ml/fusion_live.py` is re-run; the deployed fusion files are not touched by this experiment.

Strategies:
- **never**: the first model stays live.
- **weekly**: after every week, a candidate is trained on the last 150 labelled days before a
  30-day validation window ending now, shadow-scored next to the live model, and promoted only if
  validation PR-AUC gain > 1 std (paired bootstrap, 200 resamples) and its share of last-week payments >= Medium
  is within the alert budget (0.1).
- **on drift**: the same candidate and gate, but only in weeks where `ml/drift.py` flags drift against the live model's
  reference (its 30 validation days): a feature with PSI >= 0.25 (features that grow with time by design are excluded:
  b_user_unique_vpas, g_user_history_len, g_vpa_distinct_payers_total) or score PSI >= 0.1.

## Summary (per seed: mean over weeks, then mean ± std over seeds)
| strategy | PR-AUC, all weeks | recall at High, all weeks | share >= Medium, all weeks | PR-AUC, last 4 weeks | recall at High, last 4 weeks | retrains | promotions |
|---|---|---|---|---|---|---|---|
| never | 0.662 ± 0.003 | 0.602 ± 0.014 | 0.074 ± 0.011 | 0.691 ± 0.005 | 0.647 ± 0.017 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| weekly | 0.661 ± 0.003 | 0.606 ± 0.006 | 0.080 ± 0.007 | 0.688 ± 0.006 | 0.645 ± 0.005 | 13.0 ± 0.0 | 2.0 ± 0.9 |
| on drift | 0.662 ± 0.003 | 0.602 ± 0.014 | 0.074 ± 0.011 | 0.691 ± 0.005 | 0.647 ± 0.017 | 0.0 ± 0.0 | 0.0 ± 0.0 |

Drift level of the first model's weeks (all seeds): {'stable': 60, 'warning': 5}. Largest score PSI: 0.055.
Candidates not promoted, by reason (all seeds; one candidate can fail both): {'PR-AUC gain': 55, 'alert rate': 10}.
Most frequent drift triggers ("on drift" retrains): none.

## Week by week (mean over seeds)
| week | PR-AUC never | PR-AUC weekly | PR-AUC on drift | >= Medium never | >= Medium weekly | >= Medium on drift | score PSI of the first model |
|---|---|---|---|---|---|---|---|
| 1 | 0.707 | 0.707 | 0.707 | 0.087 | 0.087 | 0.087 | 0.018 |
| 2 | 0.732 | 0.731 | 0.732 | 0.075 | 0.071 | 0.075 | 0.013 |
| 3 | 0.636 | 0.631 | 0.636 | 0.074 | 0.073 | 0.074 | 0.009 |
| 4 | 0.696 | 0.694 | 0.696 | 0.087 | 0.086 | 0.087 | 0.014 |
| 5 | 0.629 | 0.625 | 0.629 | 0.073 | 0.072 | 0.073 | 0.013 |
| 6 | 0.581 | 0.592 | 0.581 | 0.055 | 0.056 | 0.055 | 0.029 |
| 7 | 0.656 | 0.658 | 0.656 | 0.092 | 0.088 | 0.092 | 0.009 |
| 8 | 0.565 | 0.562 | 0.565 | 0.061 | 0.062 | 0.061 | 0.023 |
| 9 | 0.644 | 0.646 | 0.644 | 0.068 | 0.082 | 0.068 | 0.017 |
| 10 | 0.748 | 0.751 | 0.748 | 0.082 | 0.102 | 0.082 | 0.011 |
| 11 | 0.658 | 0.631 | 0.658 | 0.065 | 0.082 | 0.065 | 0.017 |
| 12 | 0.685 | 0.693 | 0.685 | 0.083 | 0.103 | 0.083 | 0.013 |
| 13 | 0.675 | 0.678 | 0.675 | 0.064 | 0.078 | 0.064 | 0.035 |

![weekly PR-AUC, recall at High and alert rate](images/retrain_weekly.png)

Weekly numbers are noisy: one week has 1,017-1,157 payments (43-90 labelled fraud).
The PR-AUC here is on the calibrated score (isotonic steps create ties), as in `results_precheck.md`.
