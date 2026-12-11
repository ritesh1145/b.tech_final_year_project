"""
run_all.py - retrains every model and rebuilds every results file for one dataset, in the right order.
Use it for the final multi-seed run (seeds come from the config) and whenever the config settings change.

Run from the repo root:
    python ml/run_all.py                                  (v2, config.yaml)
    UPI_CONFIG=config_v3.yaml python ml/run_all.py        (v3; PowerShell: $env:UPI_CONFIG="config_v3.yaml")
    python ml/run_all.py --skip gnn                       (skip the slow GraphSAGE step, reuse gnn_preds.csv)
    python ml/run_all.py --only precheck,check            (just some steps)

GraphSAGE tuning is not a step (slow, about 40 min on v3): UPI_CONFIG=config_v3.yaml python ml/graph/tune_graphsage.py
v3 only, not steps (slow or v3-specific), run with UPI_CONFIG=config_v3.yaml:
    python ml/graph/experiment_f.py                 Experiment F, 5 seeds (~15 min)
    python ml/evaluation/importance_parity.py       edge importance on request = old inline output (~35 min)
    python ml/evaluation/replay_fusion.py           fused share of dashboard replays, cache memory (~3 min)
    python ml/graph/paper_figures.py                paper figures
    python ml/sms/generate_sms_corpus.py            realistic bank / scam SMS corpus (data/eval/sms_corpus.csv)
    python ml/sms/train_sms_model.py                SMS checker v2 (xgb_sms_v2.joblib, docs/results_sms_v2.md, ~1 min)
Experiment H (retraining loop) uses its own data stream: UPI_CONFIG=config_v3_stream.yaml python ml/retrain.py --experiment
The dataset and the feature files are NOT regenerated (they are fixed inputs); see ml/generate_v*.py and
ml/features/build_features.py for those. Each step's output goes to the console and to <docs>/run_all.log.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from config import load_config, path  # noqa: E402

STEPS = [  # (name, script, what it writes)
    ("baselines", "ml/train_baselines.py", "Experiments A, B, imbalance + xgb_abc.joblib"),
    ("text", "ml/train_text_model.py", "xgb_text.joblib (SMS-only model)"),
    ("precheck", "ml/train_precheck_model.py", "xgb_precheck.joblib + cat_precheck.joblib"),
    ("categorizer", "ml/categorize/train_categorizer.py", "Experiment I + cat_text / cat_full"),
    ("gnn", "ml/graph/train_graphsage.py", "Experiment C (GraphSAGE) + gnn_preds.csv"),
    ("explanations", "ml/graph/explanation_quality.py", "edge-explanation quality per fraud scenario"),
    ("graph_examples", "ml/graph/draw_example_graph.py", "example fraud subgraphs for the report"),
    ("fusion", "ml/fusion.py", "Experiment D (fusion)"),
    ("fusion_live", "ml/fusion_live.py", "fusion_precheck / fusion_full.joblib for the API + results_live_graph"),
    ("precision_at_k", "ml/evaluation/precision_at_k.py", "Experiment E (precision@k)"),
    ("shap", "ml/explain_global.py", "global SHAP figures"),
    ("evaluate", "ml/evaluation/evaluate.py", "figures, random vs time split, recall per type"),
    ("shap_stability", "ml/evaluation/shap_stability.py", "SHAP stability across seeds"),
    ("drift_ref", "ml/retrain.py --reference", "drift reference for /api/drift"),
    ("check", "ml/evaluation/precheck_check.py", "end-to-end /api/precheck check (must be 0 mismatches)"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated step names")
    ap.add_argument("--skip", default="", help="comma-separated step names")
    a = ap.parse_args()
    only, skip = set(filter(None, a.only.split(","))), set(filter(None, a.skip.split(",")))
    steps = [s for s in STEPS if (not only or s[0] in only) and s[0] not in skip]
    cfg = os.environ.get("UPI_CONFIG", "config.yaml")
    env = dict(os.environ, UPI_CONFIG=cfg, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    log = Path(path("out", "docs")) / "run_all.log"
    print(f"config {cfg} | seeds {load_config()['seeds']} | {len(steps)} steps | log {log}")
    done = []
    with open(log, "w", encoding="utf-8") as lf:
        for name, script, what in steps:
            t0 = time.time()
            print(f"\n=== {name}: {script}  ({what})", flush=True)
            lf.write(f"\n=== {name}: {script}\n")
            lf.flush()
            r = subprocess.run([sys.executable, *script.split()], cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
            secs = time.time() - t0
            done.append((name, r.returncode, secs))
            print(f"    {'ok' if r.returncode == 0 else 'FAILED (exit %d)' % r.returncode} in {secs / 60:.1f} min", flush=True)
            if r.returncode:
                print(f"    see {log} for the error; stopping here.")
                break
    print("\n" + "\n".join(f"{n:15s} {'ok' if c == 0 else 'FAILED'} {s / 60:5.1f} min" for n, c, s in done))
    sys.exit(max((c for _, c, _ in done), default=0))


if __name__ == "__main__":
    main()
