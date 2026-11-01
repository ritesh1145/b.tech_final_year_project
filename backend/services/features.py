"""
features.py - live history (B) and graph (C) features for the API, from the Redis feature store (guide, Phase 3).

    feats = features.get_features(txn)      # at check time, BEFORE the payment is recorded
    features.update_features(txn)           # after the check

The logic lives in ml/features/live_features.py, shared with the parity test
(ml/evaluation/feature_parity.py), which shows the values equal the offline features.csv the models were
trained on. Ids are hashed with the backend's salted hash (storage.hash_id) before they become Redis keys.

Config: REDIS_URL (default redis://localhost:6379/0). Without a Redis server it falls back to an in-memory
store (lost on restart). Load the dataset history once with:  python ml/features/live_features.py --clear
(note: that loader keys by raw ids; the API keys by hashed ids, so for the API load through this module's
load_history()).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "ml" / "features"))
from config import path  # noqa: E402
from live_features import LiveFeatureStore, connect, rows  # noqa: E402

from services.storage import hash_id

CLIENT, BACKEND = connect()


def _track_out() -> bool:
    """v3 data (with user_vpa) has the extra feature g_vpa_out_txn_24h."""
    import pandas as pd
    return "user_vpa" in pd.read_csv(path("data", "raw"), nrows=1).columns


STORE = LiveFeatureStore(CLIENT, key_fn=hash_id, track_out=_track_out())


def get_features(txn: dict) -> dict:
    return STORE.get_features(txn)


def update_features(txn: dict) -> None:
    STORE.update_features(txn)


def check_and_record(txn: dict) -> dict:
    """Features for this payment, then record it (one read + one write pipeline)."""
    return STORE.check_and_record(txn)


def load_history(until=None, clear=True) -> int:
    """Loads the dataset (optionally only rows before `until`) into the store with hashed keys."""
    import pandas as pd
    df = pd.read_csv(path("data", "raw"), parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if until is not None:
        df = df[df.timestamp < pd.Timestamp(until)]
    if clear:
        STORE.clear()
    for txn in rows(df):
        STORE.update_features(txn)
    return len(df)


STATUS = {"state": "empty", "rows": 0, "seconds": None, "error": None}


def ensure_loaded(background: bool = True):
    """Loads the dataset history once if the store is empty (always with in-memory Redis; a real Redis keeps it).
    Runs in a background thread so the API starts at once; /api/precheck answers 503 until it is 'ready'."""
    import threading
    import time

    if next(CLIENT.scan_iter("feat:user:*", count=100), None) is not None:
        STATUS.update(state="ready")
        return

    def run():
        STATUS.update(state="loading")
        t0 = time.perf_counter()
        try:
            STATUS["rows"] = load_history(clear=False)
            STATUS.update(state="ready", seconds=round(time.perf_counter() - t0, 1))
        except Exception as e:                           # noqa: BLE001
            STATUS.update(state="failed", error=f"{type(e).__name__}: {e}")

    if background:
        threading.Thread(target=run, daemon=True).start()
    else:
        run()


def ready() -> bool:
    return STATUS["state"] == "ready"


def info() -> dict:
    return {"backend": BACKEND, **STATUS}
