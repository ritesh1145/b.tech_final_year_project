# GraphSAGE tuning (validation PR-AUC)

Script: `ml/graph/tune_graphsage.py` | data: `data/raw/upi_v3.csv` | seeds [42, 43] (mean ± std) | up to 40
epochs with early stopping on validation PR-AUC, as in `train_graphsage.py`. One factor changed at a time from the
current settings, then the best value of every factor together. Chosen on **validation** PR-AUC only.

| run | hidden size | layers | neighbours per node | learning rate | val PR-AUC | test PR-AUC | s per run |
|---|---|---|---|---|---|---|---|
| current | 64 | 2 | all | 0.005 | 0.627 ± 0.021 | 0.683 ± 0.014 | 228 |
| hidden size = 32 | 32 | 2 | all | 0.005 | 0.606 ± 0.009 | 0.684 ± 0.002 | 82 |
| hidden size = 128 | 128 | 2 | all | 0.005 | 0.605 ± 0.008 | 0.681 ± 0.002 | 249 |
| layers = 1 | 64 | 1 | all | 0.005 | 0.592 ± 0.001 | 0.684 ± 0.003 | 30 |
| layers = 3 | 64 | 3 | all | 0.005 | 0.620 ± 0.020 | 0.692 ± 0.000 | 170 |
| neighbours per node = 10 | 64 | 2 | 10 | 0.005 | 0.631 ± 0.013 | 0.690 ± 0.001 | 145 |
| neighbours per node = 25 | 64 | 2 | 25 | 0.005 | 0.628 ± 0.010 | 0.692 ± 0.009 | 149 |
| learning rate = 0.002 | 64 | 2 | all | 0.002 | 0.627 ± 0.010 | 0.701 ± 0.008 | 117 |
| learning rate = 0.01 | 64 | 2 | all | 0.01 | 0.589 ± 0.004 | 0.662 ± 0.003 | 63 |
| best value of each factor | 64 | 2 | 10 | 0.002 | 0.608 ± 0.009 | 0.693 ± 0.016 | 96 |

Highest validation PR-AUC: neighbours per node = 10 (0.631 ± 0.013), +0.005 over the current settings; a setting is adopted only if the gain is larger than the std of the current setting (0.021).

**Chosen: current** (validation PR-AUC 0.627 ± 0.021). The current settings stay (config block for reference):

```yaml
gnn:
  hid: 64
  layers: 2
  max_nb: null
  lr: 0.005
```
