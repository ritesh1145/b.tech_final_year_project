"""
shap_stability.py - can a user trust the reasons shown on the risk card?

The card shows the top SHAP reasons. They are only useful if they do not change for reasons the user
cannot see. Three checks on the test period (days 75-89), for the text-only and the full (A+B+C) model:

  1. Correctness: base value + sum of SHAP values must equal the model's log-odds (TreeSHAP is exact).
  2. Seed stability: retrain the same model with 5 other random seeds (same data, same parameters as
     train_baselines.py / train_text_model.py). Do the top-3 reasons of each check stay the same?
  3. Input stability: nudge amount-like inputs by +-5% (a rounding the user would not notice) and time
     gaps by +-10%, 10 times per check. Do the top-3 reasons and the risk band stay the same?

Metrics per check, then averaged: top-1 same (the first reason), top-3 overlap (Jaccard of the
top-3 feature sets, 1 = identical), rank correlation (Spearman of |SHAP| over all features).
Checks are the ones the card shows reasons for: Medium or higher on the deployed model.

Run from the repo root:  python ml/evaluation/shap_stability.py      -> docs/results_shap_stability.md
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from services.ml_service import band  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
TOP = 3
N_PERTURB = 10
PARAMS = {"text": dict(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8),
          "full": dict(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8)}
AMOUNT_LIKE = ["a_amount", "b_amount_vs_user_mean", "b_amount_vs_user_max"]
TIME_GAPS = ["b_hours_since_last"]


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def shap_of(model, X):
    v = shap.TreeExplainer(model).shap_values(X.to_numpy(np.float32))
    return np.asarray(v[1] if isinstance(v, list) else v)


def compare(a, b):
    """a, b: SHAP matrices (rows x features) for the same checks. Mean top-1 / top-3 / Spearman."""
    ta, tb = np.argsort(-np.abs(a), axis=1)[:, :TOP], np.argsort(-np.abs(b), axis=1)[:, :TOP]
    top1 = np.mean(ta[:, 0] == tb[:, 0])
    jac = np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(ta, tb)])
    rho = np.nanmean([spearmanr(np.abs(x), np.abs(y)).statistic for x, y in zip(a, b)])
    return top1, jac, rho


df = pd.read_csv(ROOT / "data" / "processed" / "features.csv", parse_dates=["timestamp"])
day = (df.timestamp - df.timestamp.min()).dt.days
tr, te = df[day < 60], df[day >= 75]
spw = (tr.is_fraud == 0).sum() / (tr.is_fraud == 1).sum()

rows_add, rows_seed, rows_pert, rows_glob = [], [], [], []
for key, file in (("text", "xgb_text.joblib"), ("full", "xgb_abc.joblib")):
    bundle = joblib.load(ROOT / "ml" / "models" / file)
    m, F, thr = bundle["model"], bundle["features"], bundle["threshold"]
    X_all = te[F]
    p_all = m.predict_proba(X_all.to_numpy(np.float32))[:, 1]
    shown = np.array([band(p, thr) != "Low" for p in p_all])
    X = X_all[shown]
    S = shap_of(m, X)
    name = "text-only (10 features)" if key == "text" else "full A+B+C (36 features)"

    # 1. correctness (additivity)
    ex = shap.TreeExplainer(m)
    ex.shap_values(X.to_numpy(np.float32)[:1])           # shap 0.52: expected_value is 0 until the first call
    margin = m.predict(X.to_numpy(np.float32), output_margin=True)
    err = np.abs(np.ravel(ex.expected_value)[-1] + S.sum(axis=1) - margin)
    rows_add.append({"model": name, "checks": len(X), "max |base + sum(SHAP) - log-odds|": f"{err.max():.1e}"})

    # 2. seed stability
    per_seed, ranks = [], [pd.Series(np.abs(S).mean(axis=0), index=F).rank(ascending=False)]
    for s in SEEDS:
        ms = XGBClassifier(**PARAMS[key], scale_pos_weight=spw, eval_metric="aucpr", random_state=s, n_jobs=-1)
        ms.fit(tr[F], tr.is_fraud)
        Ss = shap_of(ms, X)
        per_seed.append(compare(S, Ss))
        ranks.append(pd.Series(np.abs(Ss).mean(axis=0), index=F).rank(ascending=False))
    ps = np.array(per_seed)
    rows_seed.append({"model": name, "checks": len(X),
                      "top-1 same": f"{ps[:, 0].mean():.3f} ± {ps[:, 0].std():.3f}",
                      "top-3 overlap": f"{ps[:, 1].mean():.3f} ± {ps[:, 1].std():.3f}",
                      "rank correlation": f"{ps[:, 2].mean():.3f} ± {ps[:, 2].std():.3f}"})
    R = pd.concat(ranks, axis=1)
    glob_rho = np.mean([spearmanr(R.iloc[:, 0], R.iloc[:, j]).statistic for j in range(1, R.shape[1])])
    top5 = R.iloc[:, 0].nsmallest(5).index
    rows_glob.append({"model": name, "global ranking correlation": f"{glob_rho:.3f}",
                      "deployed top-5 features in every seed's top-5":
                          f"{sum(all(R.loc[f, c] <= 5 for c in R.columns) for f in top5)} / 5"})

    # 3. input stability
    rng = np.random.default_rng(0)
    top1s, jacs, rhos, bands, dps = [], [], [], [], []
    b0 = np.array([band(p, thr) for p in p_all[shown]])
    for _ in range(N_PERTURB):
        Xp = X.copy()
        k = rng.uniform(0.95, 1.05, len(Xp))
        for f in AMOUNT_LIKE:
            if f in Xp:
                Xp[f] = Xp[f] * k
        if "a_log_amount" in Xp:
            Xp["a_log_amount"] = np.log1p(Xp["a_amount"])
        for f in TIME_GAPS:
            if f in Xp:
                Xp[f] = Xp[f] * rng.uniform(0.9, 1.1, len(Xp))
        Sp = shap_of(m, Xp)
        t1, j, r = compare(S, Sp)
        top1s.append(t1), jacs.append(j), rhos.append(r)
        pp = m.predict_proba(Xp.to_numpy(np.float32))[:, 1]
        bands.append(np.mean(np.array([band(p, thr) for p in pp]) != b0))
        dps.append(np.mean(np.abs(pp - p_all[shown])))
    rows_pert.append({"model": name, "checks": len(X), "top-1 same": f"{np.mean(top1s):.3f}",
                      "top-3 overlap": f"{np.mean(jacs):.3f}", "rank correlation": f"{np.mean(rhos):.3f}",
                      "mean |score change|": f"{np.mean(dps):.4f}", "risk band changes": f"{np.mean(bands):.2%}"})
    print(name, "done", flush=True)

rep = f"""# SHAP explanation stability

Script: `ml/evaluation/shap_stability.py`. Test period (days 75-89). Checks = test transactions the deployed
model scores Medium or higher (the ones whose risk card shows reasons). Top-{TOP} reasons, as on the card.

## 1. Correctness
TreeSHAP is exact for tree models: the base value plus the SHAP values must add up to the model output.
{md(pd.DataFrame(rows_add))}

Pitfall found while writing this check: in shap {shap.__version__}, `TreeExplainer.expected_value` is 0 until
`shap_values()` has been called once. The API reads it after the call (`ml_service._shap`), so the base value
on the risk card is correct; code that reads it first would be off by the base value (0.21 / 0.63 log-odds here).

## 2. Same data, different random seed ({len(SEEDS)} retrained models vs the deployed one)
The training uses random row and column subsampling, so a retrained model is a slightly different model.
Mean ± std over the {len(SEEDS)} seeds.

{md(pd.DataFrame(rows_seed))}

Global feature ranking (mean |SHAP| over the checks), deployed model vs each seed:

{md(pd.DataFrame(rows_glob))}

## 3. Small input changes (amounts +-5%, hours since last payment +-10%; {N_PERTURB} draws per check)
{md(pd.DataFrame(rows_pert))}

**How to read it.** Top-1 same = share of checks whose first reason is unchanged. Top-3 overlap = Jaccard of the
top-3 feature sets (1.0 identical, 0.5 = two of three shared). Rank correlation = Spearman of |SHAP| over all
features of the check.
"""
(ROOT / "docs" / "results_shap_stability.md").write_text(rep, encoding="utf-8")
print(rep)
