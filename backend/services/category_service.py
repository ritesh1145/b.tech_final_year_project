"""
category_service.py - fraud type (C1-C9) and advice for Medium-or-higher results (guide, Phase 5.3).

Uses the shared categoriser in ml/categorize/ (rules > classifier > SHAP fallback) and the
advice in backend/playbooks/playbook_v1.json. Low-risk results skip this to stay fast.
"""
import json
import sys
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd

from schemas import Factor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "categorize"))
sys.path.insert(0, str(ROOT / "ml"))
from categorizer import categorize  # noqa: E402
from config import path  # noqa: E402  (model folder from config.yaml)

PLAYBOOK = json.loads((ROOT / "backend" / "playbooks" / "playbook_v1.json").read_text(encoding="utf-8"))
MODELS, ERROR = {}, ""
try:
    MODELS = {m: joblib.load(Path(path("out", "models")) / f"cat_{m}.joblib") for m in ("text", "full")}
    for _b in MODELS.values():                           # one row per request (see ml_service.as_array)
        _b["model"].set_params(n_jobs=1)
except Exception as e:                                   # noqa: BLE001 - rules + playbook still work
    ERROR = f"{type(e).__name__}: {e}"
try:                                                     # precheck classifier (ml/train_precheck_model.py), optional
    MODELS["precheck"] = joblib.load(Path(path("out", "models")) / "cat_precheck.joblib")
    MODELS["precheck"]["model"].set_params(n_jobs=1)
except Exception:                                        # noqa: BLE001 - precheck then uses rules + SHAP fallback
    pass


def stage_of(txn_type: str) -> str:
    """A debit SMS means the money has already gone; anything else is still a decision."""
    return "post_payment" if txn_type == "debit" else "pre_payment"


def severity(band: str, stage: str) -> str:
    """Critical is set by a rule, not the model: a High score on an after-payment SMS."""
    return "Critical" if band == "High" and stage == "post_payment" else band


def _advice(cat: Optional[str], stage: str) -> dict:
    entry = PLAYBOOK.get(cat, {}).get(stage, {}) if cat else {}
    out = {lang: list(entry.get(lang, [])) for lang in ("en", "hi")}
    if stage == "post_payment":                          # recovery steps first, starting with 1930
        for lang in ("en", "hi"):
            out[lang] = PLAYBOOK["common_post_payment"][lang] + out[lang]
    labels = PLAYBOOK["action_labels"]
    out["actions"] = [{"id": a, "label": labels.get(a, a)} for a in entry.get("actions", [])]
    out["playbook_version"] = PLAYBOOK["version"]
    return out


def classify(mode: str, X: pd.DataFrame, text: str, contains_url_or_phone: int, sender_header: Optional[str],
             factors: List[Factor], band: str, txn_type: str) -> dict:
    """mode: 'text' or 'full'. X: the risk model's feature row. Returns category, stage, severity, advice."""
    stage = stage_of(txn_type)
    out = {"stage": stage, "severity": severity(band, stage), "category": None, "advice": None}
    if band == "Low":
        return out
    proba = None
    if mode in MODELS:
        b = MODELS[mode]
        proba = dict(zip(b["classes"], b["model"].predict_proba(X[b["features"]].to_numpy(dtype=np.float32))[0].tolist()))
    recent = float(X["g_user_txn_count_10min"].iloc[0]) if "g_user_txn_count_10min" in X else None
    cat = categorize(text, contains_url_or_phone, sender_header, recent, proba,
                     [(f.feature, f.impact) for f in factors])
    out["category"] = cat
    out["advice"] = _advice(cat["primary"], stage)
    return out