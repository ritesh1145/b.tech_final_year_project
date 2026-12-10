"""
results_service.py - model metrics for the dashboard (guide, Phase 7.1), read from the results
files in the dataset's docs folder (docs/ for v2, docs/v3/ for v3). Nothing is retrained or loaded here; if a file is missing it is just skipped.
"""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
from config import path  # noqa: E402  (results folder of the dataset the backend serves)

DOCS = Path(path("out", "docs"))
_NUM = re.compile(r"^\s*(-?[\d.]+)\s*(?:±\s*([\d.]+))?\s*$")


def _num(s):
    """'0.993 ± 0.001' -> (0.993, 0.001); '0.7' -> (0.7, None); anything else -> (None, None)."""
    m = _NUM.match(str(s))
    return (float(m.group(1)), float(m.group(2)) if m.group(2) else None) if m else (None, None)


def _md_tables(path: Path):
    """Yields (heading, rows) for every markdown table, rows as dicts keyed by the header."""
    heading, header, rows = "", None, []
    for line in path.read_text(encoding="utf-8").splitlines() + [""]:
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if header is None:
                header = cells
            elif not set("".join(cells)) <= set("-: "):
                rows.append(dict(zip(header, cells)))
        elif header is not None:
            yield heading, rows
            header, rows = None, []


def _metrics(r: dict) -> dict:
    out = {}
    for key in ("PR_AUC", "ROC_AUC", "Precision", "Recall", "F1"):
        mean, std = _num(r.get(key, ""))
        out[key.lower()] = mean
        out[key.lower() + "_std"] = std
    return out


def risk_models() -> list:
    out = []
    for fname, group in (("results_models.csv", "Baselines (A+B+C features)"),
                         ("results_ablation.csv", "Feature ablation (XGBoost)")):
        f = DOCS / fname
        if f.exists():
            with f.open(encoding="utf-8") as fh:
                out += [{"model": r["Experiment"], "group": group, "source": fname, **_metrics(r)}
                        for r in csv.DictReader(fh)]
    f = DOCS / "results_gnn.md"
    if f.exists():
        for heading, rows in _md_tables(f):
            if "PR_AUC" in (rows[0] if rows else {}):
                out += [{"model": r["Model"], "group": "GraphSAGE", "source": f.name, **_metrics(r)} for r in rows]
    return out


def categorizer() -> list:
    f = DOCS / "results_categorizer.md"
    if not f.exists():
        return []
    out = []
    for heading, rows in _md_tables(f):
        if rows and "Macro_F1" in rows[0]:
            out += [{"setting": heading, "method": r["Method"], "macro_f1": _num(r["Macro_F1"])[0],
                     "accuracy": _num(r["Accuracy"])[0]} for r in rows]
    return out
