"""
storage.py - MongoDB storage for every check, its explanation and its feedback (guide, Phase 6).

Collections
  predictions   pred_id, created_at, mode, stage, txn_id, account_id, user_hash, payee_hash, features (snapshot),
                scores, risk_level, severity, category, suggestions_shown, model_version,
                playbook_version, latency_ms, user_action, feedback_label
  explanations  pred_id, shap_values, base_value, graph_reasons
  feedback      pred_id, source, label, true_category, confidence, suggestion_followed, outcome
  entities      entity_id (hashed VPA), payers, fan_in, checks, reports, confirmed_fraud,
                reputation, category_counts
  raw_sms       pred_id, user_hash, sms_text, response - deleted automatically after 7 days (TTL)

Accounts, sign-in sessions and failed sign-ins live in the same database (services/auth.py); every check
stores the account_id of whoever made it, so a user sees only their own checks.

The feature snapshot is what retraining uses later, so no feature is ever recomputed with
knowledge of the future.

Privacy: user ids and VPAs are stored only as salted HMAC-SHA256 hashes. The salt comes from
the HASH_SALT environment variable, never from the database.

Config (environment variables):
  MONGO_URL  default mongodb://localhost:27017      MONGO_DB  default upi_fraud
  HASH_SALT  secret salt for hashing                 STORAGE   "mongo" (default) or "memory"
If MongoDB cannot be reached, it falls back to an in-memory database (mongomock) so the
demo still works; /api/health shows which one is in use.
"""
import hashlib
import hmac
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

RAW_SMS_TTL = 7 * 24 * 3600
_DEV_SALT = "dev-only-salt-change-me"
SALT = os.environ.get("HASH_SALT", _DEV_SALT).encode()


def now():
    return datetime.now(timezone.utc).replace(tzinfo=None)      # MongoDB stores naive UTC


def hash_id(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    return hmac.new(SALT, value.strip().lower().encode(), hashlib.sha256).hexdigest()[:24]


def new_pred_id() -> str:
    return "P" + uuid.uuid4().hex[:11]


def reputation(reports: int, confirmed: int) -> float:
    """1.0 = no complaints. Each report costs 0.15, each confirmed fraud 0.35."""
    return round(max(0.0, 1.0 - 0.15 * reports - 0.35 * confirmed), 2)


def _connect():
    if os.environ.get("STORAGE", "mongo") != "memory":
        try:
            from pymongo import MongoClient
            client = MongoClient(os.environ.get("MONGO_URL", "mongodb://localhost:27017"),
                                 serverSelectionTimeoutMS=1500)
            client.admin.command("ping")
            return client[os.environ.get("MONGO_DB", "upi_fraud")], "mongodb", ""
        except Exception as e:                           # noqa: BLE001
            reason = f"{type(e).__name__}: MongoDB not reachable"
    else:
        reason = "STORAGE=memory"
    import mongomock
    return mongomock.MongoClient()["upi_fraud"], "memory (data is lost on restart)", reason


def setup(db):
    db.predictions.create_index("pred_id", unique=True)
    db.predictions.create_index([("created_at", 1)])
    db.predictions.create_index([("user_hash", 1), ("created_at", -1)])
    db.predictions.create_index([("account_id", 1), ("created_at", -1)])
    db.predictions.create_index([("model_version", 1)])
    db.predictions.create_index([("risk_level", 1), ("created_at", -1)])
    db.explanations.create_index("pred_id")
    db.feedback.create_index([("pred_id", 1)])
    db.feedback.create_index([("label", 1), ("created_at", 1)])
    db.entities.create_index("entity_id", unique=True)
    db.raw_sms.create_index("pred_id")
    db.raw_sms.create_index("created_at", expireAfterSeconds=RAW_SMS_TTL)   # raw text auto-deleted


DB, BACKEND, FALLBACK_REASON = _connect()
setup(DB)


# ---------------- writes ----------------
def save_prediction(pred_id: str, response: dict, *, mode: str, user_id: Optional[str], payee: Optional[str],
                    features: dict, sms_text: str, txn_id: Optional[str] = None, latency_ms: float = 0.0,
                    account_id: Optional[str] = None):
    t = now()
    user_hash, payee_hash = hash_id(user_id), hash_id(payee)
    cat, adv = response.get("category") or {}, response.get("advice") or {}
    DB.predictions.insert_one({
        "pred_id": pred_id, "created_at": t, "mode": mode, "stage": response.get("stage"), "txn_id": txn_id,
        "account_id": account_id, "user_hash": user_hash, "payee_hash": payee_hash,
        "features": {k: float(v) for k, v in features.items()},
        "scores": _scores(response), "risk_level": response["risk_band"],
        "severity": response.get("severity"),
        "category": {k: cat.get(k) for k in ("primary", "secondary", "confidence", "source")} if cat else None,
        "suggestions_shown": {"en": adv.get("en", []), "actions": [a["id"] for a in adv.get("actions", [])]} if adv else None,
        "model_version": response["model_version"], "playbook_version": adv.get("playbook_version"),
        "latency_ms": latency_ms, "user_action": None, "feedback_label": None,
    })
    graph = response.get("graph_evidence") or {}
    summary = {k: v for k, v in (graph.get("summary") or {}).items() if k != "payee"}   # numbers only, no raw ids
    DB.explanations.insert_one({
        "pred_id": pred_id, "created_at": t, "shap_values": response.get("top_factors", []),
        "base_value": response.get("base_value"),
        "graph_reasons": {"summary": summary, "n_nodes": len(graph.get("nodes", [])),
                          "n_edges": len(graph.get("edges", []))} if graph else None,
    })
    DB.raw_sms.insert_one({"pred_id": pred_id, "user_hash": user_hash, "account_id": account_id, "created_at": t,
                           "sms_text": sms_text, "response": response})
    if payee_hash:
        DB.entities.update_one({"entity_id": payee_hash},
                               {"$setOnInsert": {"reports": 0, "confirmed_fraud": 0, "reputation": 1.0,
                                                 "category_counts": {}, "created_at": t},
                                "$addToSet": {"payers": user_hash}, "$inc": {"checks": 1},
                                "$set": {"last_seen": t}}, upsert=True)
        _refresh_entity(payee_hash)
    return t


def _scores(response: dict) -> dict:
    """Shown risk score, plus the XGBoost-only and GraphSAGE scores when the graph score was fused in
    (drift monitoring compares the XGBoost-only score with the model's validation scores)."""
    out = {"risk": response["risk_score"]}
    g = response.get("graph_score") or {}
    if g:
        out["xgb"] = g.get("xgb_score")
        if g.get("graphsage_prob") is not None:
            out["graphsage"] = round(float(g["graphsage_prob"]), 4)
    return out


def recent_checks(mode: str, limit: int = 500) -> list:
    """Feature snapshots and scores of the most recent stored checks of one mode (for /api/drift)."""
    return list(DB.predictions.find({"mode": mode}, {"_id": 0, "features": 1, "scores": 1, "created_at": 1})
                .sort("created_at", -1).limit(limit))


def _refresh_entity(entity_hash: str):
    e = DB.entities.find_one({"entity_id": entity_hash})
    if e:
        DB.entities.update_one({"entity_id": entity_hash}, {"$set": {
            "fan_in": len([p for p in e.get("payers", []) if p]),
            "reputation": reputation(e.get("reports", 0), e.get("confirmed_fraud", 0))}})


def save_feedback(pred_id: str, fb: dict) -> Optional[dict]:
    pred = DB.predictions.find_one({"pred_id": pred_id})
    if not pred:
        return None
    doc = {"pred_id": pred_id, "created_at": now(), **fb}
    DB.feedback.insert_one(dict(doc))
    DB.predictions.update_one({"pred_id": pred_id}, {"$set": {"feedback_label": fb["label"]}})
    if fb["label"] == "fraud" and pred.get("payee_hash"):
        inc = {"confirmed_fraud": 1}
        cat = fb.get("true_category") or (pred.get("category") or {}).get("primary")
        if cat:
            inc[f"category_counts.{cat}"] = 1
        DB.entities.update_one({"entity_id": pred["payee_hash"]}, {"$inc": inc})
        _refresh_entity(pred["payee_hash"])
    return doc


def report_vpa(vpa: str, reason: Optional[str], user_id: Optional[str]) -> dict:
    h = hash_id(vpa)
    DB.entities.update_one({"entity_id": h},
                           {"$setOnInsert": {"confirmed_fraud": 0, "category_counts": {}, "checks": 0,
                                             "payers": [], "created_at": now()},
                            "$inc": {"reports": 1}, "$set": {"last_seen": now()},
                            "$push": {"report_log": {"at": now(), "reason": reason, "by": hash_id(user_id)}}},
                           upsert=True)
    _refresh_entity(h)
    return entity_risk(vpa)


def set_action(pred_id: str, action: str) -> bool:
    return DB.predictions.update_one({"pred_id": pred_id},
                                     {"$set": {"user_action": action, "action_at": now()}}).matched_count == 1


def delete_user_data(user_id: str) -> dict:
    h = hash_id(user_id)
    ids = [p["pred_id"] for p in DB.predictions.find({"user_hash": h}, {"pred_id": 1})]
    out = {"predictions": DB.predictions.delete_many({"user_hash": h}).deleted_count,
           "explanations": DB.explanations.delete_many({"pred_id": {"$in": ids}}).deleted_count,
           "feedback": DB.feedback.delete_many({"pred_id": {"$in": ids}}).deleted_count,
           "raw_sms": DB.raw_sms.delete_many({"user_hash": h}).deleted_count}
    DB.entities.update_many({"payers": h}, {"$pull": {"payers": h}})
    return out


def delete_account_data(account_id: str, upi_user_id: Optional[str] = None) -> dict:
    """Everything stored for one account: its checks, their explanations, feedback and SMS text, plus (if the
    account is linked to a UPI user id) the checks stored under that id."""
    q = {"account_id": account_id}
    ids = [p["pred_id"] for p in DB.predictions.find(q, {"pred_id": 1})]
    out = {"predictions": DB.predictions.delete_many(q).deleted_count,
           "explanations": DB.explanations.delete_many({"pred_id": {"$in": ids}}).deleted_count,
           "feedback": DB.feedback.delete_many({"pred_id": {"$in": ids}}).deleted_count,
           "raw_sms": DB.raw_sms.delete_many({"$or": [q, {"pred_id": {"$in": ids}}]}).deleted_count}
    if upi_user_id:
        for k, v in delete_user_data(upi_user_id).items():
            out[k] += v
    return out


def owner(pred_id: str) -> Optional[str]:
    """account_id that made this check ("" if none, None if the check does not exist)."""
    p = DB.predictions.find_one({"pred_id": pred_id}, {"account_id": 1})
    return None if p is None else (p.get("account_id") or "")


# ---------------- reads ----------------
def entity_risk(vpa: Optional[str]) -> Optional[dict]:
    e = DB.entities.find_one({"entity_id": hash_id(vpa)}) if vpa else None
    if not e:
        return None
    return {"reputation": e.get("reputation", 1.0), "reports": e.get("reports", 0),
            "confirmed_fraud": e.get("confirmed_fraud", 0), "fan_in": e.get("fan_in", 0),
            "checks": e.get("checks", 0), "category_counts": e.get("category_counts", {})}


SMS_DELETED = "(SMS text deleted after 7 days)"


def _history_row(p: dict) -> dict:
    raw = DB.raw_sms.find_one({"pred_id": p["pred_id"]}, {"_id": 0}) or {}
    resp = raw.get("response")
    if not resp:                                         # raw SMS expired: rebuild what we can from the other collections
        ex = DB.explanations.find_one({"pred_id": p["pred_id"]}, {"_id": 0}) or {}
        resp = {"id": p["pred_id"], "mode": p.get("mode", "text_only"), "risk_score": p["scores"]["risk"],
                "risk_band": p["risk_level"], "severity": p.get("severity"), "stage": p.get("stage"),
                "category": p.get("category"), "model_version": p.get("model_version"),
                "top_factors": ex.get("shap_values", []), "base_value": ex.get("base_value"),
                "parsed": {"txn_type": "unknown"}}
    return {**resp, "sms_text": raw.get("sms_text", SMS_DELETED), "sms_deleted": "sms_text" not in raw,
            "created_at": p["created_at"].isoformat(), "user_action": p.get("user_action"),
            "feedback_label": p.get("feedback_label")}


def _day(s: Optional[str], end: bool = False) -> Optional[datetime]:
    """'2026-10-22' -> that midnight; for date_to the next midnight, so the whole day is included."""
    if not s:
        return None
    d = datetime.fromisoformat(s)
    return d + timedelta(days=1) if end and len(s) <= 10 else d


def history(limit: int = 20, level: Optional[str] = None, unlabelled: bool = False, category: Optional[str] = None,
            date_from: Optional[str] = None, date_to: Optional[str] = None, mode: Optional[str] = None,
            account_id: Optional[str] = None):
    """Recent checks for the page. The full response is only kept for 7 days (raw_sms TTL).
    level may be one band or several separated by commas (e.g. "Medium,High")."""
    q = {"account_id": account_id} if account_id else {}
    if level:
        levels = [x.strip() for x in level.split(",") if x.strip()]
        q["risk_level"] = levels[0] if len(levels) == 1 else {"$in": levels}
    if unlabelled:
        q["feedback_label"] = None
    if category:
        q["category.primary"] = category
    if mode:
        q["mode"] = mode
    start, end = _day(date_from), _day(date_to, end=True)
    if start or end:
        q["created_at"] = {**({"$gte": start} if start else {}), **({"$lt": end} if end else {})}
    limit = max(1, min(limit, 500))
    return [_history_row(p) for p in DB.predictions.find(q, {"_id": 0}).sort("created_at", -1).limit(limit)]


def history_item(pred_id: str) -> Optional[dict]:
    p = DB.predictions.find_one({"pred_id": pred_id}, {"_id": 0})
    return _history_row(p) if p else None


def get_prediction(pred_id: str) -> Optional[dict]:
    p = DB.predictions.find_one({"pred_id": pred_id}, {"_id": 0})
    if p:
        p["explanation"] = DB.explanations.find_one({"pred_id": pred_id}, {"_id": 0, "pred_id": 0})
        p["feedback"] = list(DB.feedback.find({"pred_id": pred_id}, {"_id": 0}))
    return p


def stats() -> dict:
    by_level = {d["_id"]: d["n"] for d in DB.predictions.aggregate(
        [{"$group": {"_id": "$risk_level", "n": {"$sum": 1}}}])}
    by_label = {str(d["_id"]): d["n"] for d in DB.feedback.aggregate(
        [{"$group": {"_id": "$label", "n": {"$sum": 1}}}])}
    return {"total": DB.predictions.count_documents({}), "by_band": by_level, "feedback": by_label,
            "entities": DB.entities.count_documents({}),
            "last_week": DB.predictions.count_documents({"created_at": {"$gte": now() - timedelta(days=7)}})}


def trends(days: int = 30) -> list:
    """Per day: checks by risk level, by fraud type and feedback labels. [] when nothing is stored."""
    since = now().replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=max(days, 1) - 1)
    day = {"$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}}
    out = {}

    def row(d):
        return out.setdefault(d, {"date": d, "total": 0, "by_level": {}, "by_category": {}, "feedback": {}})

    for g in DB.predictions.aggregate([{"$match": {"created_at": {"$gte": since}}},
                                       {"$group": {"_id": {"day": day, "level": "$risk_level"}, "n": {"$sum": 1}}}]):
        r = row(g["_id"]["day"])
        r["by_level"][g["_id"]["level"]] = g["n"]
        r["total"] += g["n"]
    for g in DB.predictions.aggregate([{"$match": {"created_at": {"$gte": since}, "category.primary": {"$ne": None}}},
                                       {"$group": {"_id": {"day": day, "cat": "$category.primary"}, "n": {"$sum": 1}}}]):
        if g["_id"].get("cat"):                          # mongomock omits a missing key instead of null
            row(g["_id"]["day"])["by_category"][g["_id"]["cat"]] = g["n"]
    for g in DB.feedback.aggregate([{"$match": {"created_at": {"$gte": since}}},
                                    {"$group": {"_id": {"day": day, "label": "$label"}, "n": {"$sum": 1}}}]):
        row(g["_id"]["day"])["feedback"][g["_id"]["label"]] = g["n"]
    return [out[d] for d in sorted(out)]


def predictions_per_model() -> list:
    return [{"model_version": d["_id"], "predictions": d["n"]} for d in DB.predictions.aggregate(
        [{"$group": {"_id": "$model_version", "n": {"$sum": 1}}}, {"$sort": {"n": -1}}])]


def info() -> dict:
    return {"backend": BACKEND, "fallback_reason": FALLBACK_REASON or None,
            "hash_salt": "default (set HASH_SALT!)" if SALT == _DEV_SALT.encode() else "from environment"}
