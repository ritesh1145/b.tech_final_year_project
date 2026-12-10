"""
config.py - reads config.yaml (data paths, time split, seeds, output folders).

    from config import load_config, split_masks
    cfg = load_config()
    train, val, test = split_masks(df.timestamp)

The split is computed from the date range, so a 90-day and a 180-day dataset both work:
day d = whole days since the first timestamp, n = last day + 1,
train = d < round(train_frac * n), validation = d < round((train_frac + val_frac) * n), test = rest.
With 90 days this is exactly the old hard-coded split (day < 60 | 60-74 | >= 75).

Set UPI_CONFIG=<file> to use another config (e.g. config_v3.yaml). Paths are relative to the repo root.
"""
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=None)
def load_config(path=None):
    path = Path(path or os.environ.get("UPI_CONFIG", "config.yaml"))
    if not path.is_absolute():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for d in cfg["out"].values():
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    for p in cfg["data"].values():
        (ROOT / p).parent.mkdir(parents=True, exist_ok=True)
    return cfg


def path(section, key):
    """Absolute path of a config entry, e.g. path('data', 'raw') or path('out', 'models')."""
    return str(ROOT / load_config()[section][key])


def split_days(timestamps):
    """(train_end, val_end, n_days): train = day < train_end, validation = day < val_end."""
    s = load_config()["split"]
    day = (timestamps - timestamps.min()).dt.days
    n = int(day.max()) + 1
    return round(s["train_frac"] * n), round((s["train_frac"] + s["val_frac"]) * n), n


def split_masks(timestamps):
    """Boolean masks (train, val, test) over a pandas Series of timestamps."""
    tr_end, va_end, _ = split_days(timestamps)
    day = (timestamps - timestamps.min()).dt.days
    return day < tr_end, (day >= tr_end) & (day < va_end), day >= va_end


def split_ranges(timestamps):
    """Day ranges as text, e.g. ('0-59', '60-74', '75-89')."""
    a, b, n = split_days(timestamps)
    return f"0-{a - 1}", f"{a}-{b - 1}", f"{b}-{n - 1}"


def split_label(timestamps):
    """Human-readable split, e.g. 'Train days 0-59 | validation 60-74 | test 75-89'."""
    return "Train days {} | validation {} | test {}".format(*split_ranges(timestamps))


def xgb_params(model="full"):
    """XGBoost settings for 'full' or 'precheck' from the xgb: section (old defaults if the section is missing)."""
    default = dict(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8)
    return {**default, **(load_config().get("xgb", {}).get(model) or {})}


def risk_rule():
    """The risk: section - high_precision, medium_recall, alert_budget (None = no cap)."""
    r = {"high_precision": 0.8, "medium_recall": 0.9, "alert_budget": None}
    r.update(load_config().get("risk") or {})
    return r
