"""
evaluate.py - evaluation checks and figures for the guide meeting / paper.

  1. "Too easy" test: single rules (e.g. amount > 50000) must score F1 well below 0.5
  2. Random stratified split vs time-ordered split (why the time split is the honest one)
  3. PR curves of the four baselines (time split)
  4. Confusion matrices: SMS-only vs A+B+C XGBoost
  5. Recall per fraud scenario and false-positive rate per legit scenario, by feature set

Same features, models and time split as ml/train_baselines.py. Threshold = best F1 on
validation, frozen for test. Writes <out.docs>/results_evaluation.md and <out.images>/eval_*.png.

Run from the repo root:  python ml/evaluation/evaluate.py
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import load_config, path, split_masks, split_ranges, xgb_params  # noqa: E402

warnings.filterwarnings("ignore")
SEEDS = load_config()["seeds"]
IMG, DOCS = path("out", "images"), path("out", "docs")

# ---- chart style (light surface, recessive axes, fixed categorical order) ----
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # blue, orange, aqua, yellow
BLUES = LinearSegmentedColormap.from_list("blues", ["#f3f7fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "axes.axisbelow": True,
})

# ---- data, features, split (same as train_baselines.py) ----
df = pd.read_csv(path("data", "features"), parse_dates=["timestamp"])
TR, VA, TE = split_masks(df["timestamp"])
D_TR, D_VA, D_TE = split_ranges(df["timestamp"])
A = [c for c in df if c.startswith("a_")]
B = [c for c in df if c.startswith("b_")]
C = [c for c in df if c.startswith("g_")]
SETS = {"SMS only (A)": A, "+ history (A+B)": A + B, "+ graph (A+B+C)": A + B + C}
ALL = A + B + C
y = df.is_fraud


def make(name, seed, spw):
    if name == "LogReg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                      class_weight="balanced_subsample", random_state=seed)
    if name == "XGBoost":
        return XGBClassifier(**xgb_params("full"), scale_pos_weight=spw, eval_metric="aucpr",
                             n_jobs=-1, random_state=seed)
    return LGBMClassifier(n_estimators=300, learning_rate=0.08, num_leaves=31, subsample=0.8,
                          colsample_bytree=0.8, scale_pos_weight=spw, random_state=seed, verbose=-1, n_jobs=-1)


def best_threshold(yv, p):
    pr, rc, th = precision_recall_curve(yv, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)
    return float(th[int(np.argmax(f1))])


def fit_predict(name, feats, tr, va, te, seed=42):
    """Returns test probabilities and the validation-chosen threshold."""
    spw = (y[tr] == 0).sum() / (y[tr] == 1).sum()
    m = make(name, seed, spw).fit(df.loc[tr, feats], y[tr])
    thr = best_threshold(y[va], m.predict_proba(df.loc[va, feats])[:, 1])
    return m.predict_proba(df.loc[te, feats])[:, 1], thr


def metrics(yt, p, thr):
    yhat = (p >= thr).astype(int)
    return dict(PR_AUC=average_precision_score(yt, p), Precision=precision_score(yt, yhat, zero_division=0),
                Recall=recall_score(yt, yhat), F1=f1_score(yt, yhat))


def md(t):
    s = ["| " + " | ".join(str(c) for c in t.columns) + " |", "|" + "---|" * len(t.columns)]
    return "\n".join(s + ["| " + " | ".join(str(x) for x in r) + " |" for r in t.values])


def mean_std(rows):
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows])
        out[k] = f"{v.mean():.3f} ± {v.std():.3f}"
    return out


# ================= 1. "Too easy" test =================
te = df[TE]
RULES = {
    "amount > 50000": te.a_amount > 50000,
    "contains link or phone": te.a_contains_url_or_phone == 1,
    "urgency >= 4": te.a_urgency >= 4,
    "payee name has a scam word": te.a_vpa_scam_word == 1,
    "sender is not a registered bank header": te.a_sender_registered == 0,
    "first payment to this payee": te.g_user_is_new_vpa == 1,
    "2+ payments in the last 10 min": te.g_user_txn_count_10min >= 2,
}
if "g_vpa_out_txn_24h" in te:                           # v3 only: payee account forwarded money
    RULES["payee account sent money in the last 24h"] = te.g_vpa_out_txn_24h >= 1
rule_rows = []
for name, hit in RULES.items():
    yhat = hit.astype(int)
    rule_rows.append({"Single rule": name, "Flags": int(yhat.sum()),
                      "Precision": round(precision_score(te.is_fraud, yhat, zero_division=0), 3),
                      "Recall": round(recall_score(te.is_fraud, yhat), 3), "F1": round(f1_score(te.is_fraud, yhat), 3)})
t_rules = pd.DataFrame(rule_rows)
print(t_rules.to_string(index=False))

# ================= 2. Random vs time split =================
split_rows = []
for label, feats in [("SMS only (A)", A), ("A+B+C", ALL)]:
    res_time = [metrics(y[TE], *fit_predict("XGBoost", feats, TR, VA, TE, s)) for s in SEEDS]
    res_rand = []
    for s in SEEDS:
        idx_tr, idx_rest = train_test_split(df.index, test_size=0.3, stratify=y, random_state=s)
        idx_va, idx_te = train_test_split(idx_rest, test_size=0.5, stratify=y[idx_rest], random_state=s)
        mk = lambda ix: df.index.isin(ix)  # noqa: E731
        res_rand.append(metrics(y[mk(idx_te)], *fit_predict("XGBoost", feats, mk(idx_tr), mk(idx_va), mk(idx_te), s)))
    split_rows.append({"Features": label, "Split": "time-ordered (honest)", **mean_std(res_time)})
    split_rows.append({"Features": label, "Split": "random stratified", **mean_std(res_rand)})
t_split = pd.DataFrame(split_rows)
print(t_split.to_string(index=False))

# ================= 3. PR curves (time split, seed 42) =================
fig, ax = plt.subplots(figsize=(7, 4.6))
pr_rows = []
for i, name in enumerate(["LogReg", "RandomForest", "XGBoost", "LightGBM"]):
    p, thr = fit_predict(name, ALL, TR, VA, TE)
    pr, rc, _ = precision_recall_curve(y[TE], p)
    ap = average_precision_score(y[TE], p)
    pr_rows.append({"Model": name, "PR_AUC": round(ap, 3)})
    ax.plot(rc, pr, color=SERIES[i], lw=2, label=f"{name} (PR-AUC {ap:.3f})", drawstyle="steps-post")
zoom = min(r["PR_AUC"] for r in pr_rows) > 0.9          # easy data: zoom in; harder data: full range
ax.set(xlim=(0.5, 1.005) if zoom else (0, 1.005), ylim=(0.4, 1.02) if zoom else (0, 1.02),
       xlabel="Recall (share of fraud caught)", ylabel="Precision (share of alerts that are fraud)")
ax.set_title(f"Precision-recall on the test period (days {D_TE}), features A+B+C", pad=20)
ax.text(0, 1.01, ("Zoomed to recall 0.5-1 and precision 0.4-1. " if zoom else "")
        + f"A random guess would sit at precision {y[TE].mean():.2f}.",
        transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")
ax.legend(loc="lower left")
fig.tight_layout(); fig.savefig(f"{IMG}/eval_pr_curves.png", dpi=160); plt.close(fig)

# ================= 4 + 5. Confusion matrices and per-scenario recall =================
preds = {}
for label, feats in SETS.items():
    p, thr = fit_predict("XGBoost", feats, TR, VA, TE)
    preds[label] = (p >= thr).astype(int)

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
cm_rows = []
for ax, label in zip(axes, ["SMS only (A)", "+ graph (A+B+C)"]):
    cm = confusion_matrix(y[TE], preds[label])
    tn, fp, fn, tp = cm.ravel()
    cm_rows.append({"Model": f"XGBoost {label}", "TN": tn, "FP (false alarms)": fp, "FN (missed fraud)": fn, "TP": tp})
    ax.imshow(np.log1p(cm), cmap=BLUES)
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, f"{v:,}", ha="center", va="center", fontsize=13, fontweight="bold",
                color="white" if np.log1p(v) > np.log1p(cm.max()) * 0.6 else INK)
    ax.set_xticks([0, 1], ["legit", "fraud"]); ax.set_yticks([0, 1], ["legit", "fraud"])
    ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.grid(False)
    ax.set_title(f"XGBoost, {label}", fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
fig.suptitle("Confusion matrices on the test period (threshold chosen on validation)", x=0.02, ha="left",
             fontweight="bold", fontsize=12)
fig.tight_layout(); fig.savefig(f"{IMG}/eval_confusion.png", dpi=160); plt.close(fig)

tt = df.loc[TE, ["fraud_scenario", "is_fraud"]].copy()
for label in SETS:
    tt[label] = preds[label]
scen_fr = tt[tt.is_fraud == 1].groupby("fraud_scenario")[list(SETS)].mean().round(3)
scen_fr.insert(0, "n_test", tt[tt.is_fraud == 1].groupby("fraud_scenario").size())
scen_lg = tt[tt.is_fraud == 0].groupby("fraud_scenario")[list(SETS)].mean().round(3)
scen_lg.insert(0, "n_test", tt[tt.is_fraud == 0].groupby("fraud_scenario").size())

order = scen_fr.sort_values("+ graph (A+B+C)").index
fig, ax = plt.subplots(figsize=(7.6, 4.4))
h = 0.26
yy = np.arange(len(order))
for i, label in enumerate(SETS):
    ax.barh(yy + (1 - i) * h, scen_fr.loc[order, label], height=h, color=SERIES[i], label=label,
            edgecolor=SURFACE, linewidth=2)
ax.set_yticks(yy, order); ax.set_xlim(0, 1.0); ax.grid(axis="y", visible=False)
ax.set_xlabel("Recall on test-period fraud (share caught)")
ax.set_title("Which scams each feature set catches", pad=28)
ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=3, fontsize=9)
fig.tight_layout(); fig.savefig(f"{IMG}/eval_recall_by_scenario.png", dpi=160); plt.close(fig)

# ================= report =================
fmt = lambda t: t.reset_index().rename(columns={"fraud_scenario": "scenario"})  # noqa: E731

fails = t_rules[t_rules.F1 >= 0.5]
if len(fails):
    rules_verdict = ("**Fails for: " + ", ".join(f"`{r}` (F1 {f:.3f})" for r, f in zip(fails["Single rule"], fails.F1))
                     + ".** One field on its own catches a large share of fraud, which real data would not allow "
                       "(real mules rarely have scam-looking names). This is a generator shortcut to fix: give most "
                       "mule accounts ordinary personal names, then re-run all experiments. All other single rules "
                       f"stay below 0.5 (best {t_rules[t_rules.F1 < 0.5].F1.max():.3f}).")
else:
    model_f1 = [float(v.split()[0]) for v in t_split[t_split.Split.str.startswith("time")].F1]
    rules_verdict = (f"Passes: every single rule stays below F1 0.5 (best {t_rules.F1.max():.3f}), well below the "
                     f"models ({min(model_f1):.2f}-{max(model_f1):.2f}), so no one shortcut solves the task.")


def pr_mean(feat, split):
    return float(t_split[(t_split.Features == feat) & (t_split.Split.str.startswith(split))].PR_AUC.iloc[0].split()[0])


gaps = {f: pr_mean(f, "random") - pr_mean(f, "time") for f in t_split.Features.unique()}
split_verdict = ("Random minus time-ordered PR-AUC: " + ", ".join(f"{f} {g:+.3f}" for f, g in gaps.items()) + ". "
                 + ("The two splits give almost the same score here, because the history and graph features are "
                    "already computed only from earlier transactions, so a random split leaks little. "
                    if max(abs(g) for g in gaps.values()) < 0.02 else
                    "The random split looks better, because it mixes transactions of the same fraud event into "
                    "train and test. " if max(gaps.values()) >= 0.02 else
                    "The random split scores lower here and depends on how each fraud event is cut between train "
                    "and test (see the std over seeds). ")
                 + "We still report the time-ordered split as the main result, because it matches deployment: "
                   "the model is always tested on later transactions than it was trained on.")
rep = f"""# Evaluation checks (time-ordered split unless stated)

Train days {D_TR} | validation {D_VA} | test {D_TE} ({int(TE.sum())} rows, {y[TE].mean():.1%} fraud).
Threshold = best F1 on validation, frozen for test. Generated by `ml/evaluation/evaluate.py`.

## 1. Is the data too easy? Single rules on the test period
The guide's test: a single rule such as `amount > 50000` must score F1 well below 0.5.
{md(t_rules)}

{rules_verdict}

## 2. Random split vs time-ordered split (XGBoost, mean ± std over {len(SEEDS)} seeds)
{md(t_split)}

{split_verdict}

## 3. Precision-recall curves (A+B+C, seed 42)
![PR curves](images/eval_pr_curves.png)

{md(pd.DataFrame(pr_rows))}

## 4. Confusion matrices
![Confusion matrices](images/eval_confusion.png)

{md(pd.DataFrame(cm_rows))}

## 5. Recall per fraud scenario, by feature set
![Recall by scenario](images/eval_recall_by_scenario.png)

{md(fmt(scen_fr))}

False-positive rate per legitimate scenario (share wrongly flagged):
{md(fmt(scen_lg))}
"""
open(f"{DOCS}/results_evaluation.md", "w", encoding="utf-8").write(rep)
print(f"saved {DOCS}/results_evaluation.md and {IMG}/eval_*.png")
