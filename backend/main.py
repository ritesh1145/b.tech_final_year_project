"""
UPI Fraud XAI - backend.
Run (from the backend folder):  uvicorn main:app --reload      Docs: http://127.0.0.1:8000/docs
Dataset: v3 by default (config_v3.yaml: models, data and results from ml/models/v3, data/.../v3, docs/v3).
         To serve the v2 models instead:  $env:UPI_CONFIG="config.yaml"; uvicorn main:app
Storage: MongoDB from docker-compose.yml (docker compose up -d); falls back to in-memory if it is not running.
"""
import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime
from typing import Optional

os.environ.setdefault("UPI_CONFIG", "config_v3.yaml")   # must be set before the services read the config

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from schemas import (ActionIn, AdminUserIn, AlertMessage, AnalyzeResponse, Factor, FeedbackIn, LoginIn, ParsedSMS,
                     PasswordIn, PrecheckIn, ProfileIn, RegisterIn, ReportVpaIn, SMSRequest)
from services.sms_parser import parse_sms
from services.scoring import score_sms, band as rule_band, MODEL_VERSION as RULE_VERSION
from services.ml_service import SERVICE
from services import graph_service, category_service, storage, results_service, features, precheck_service, auth
from services.auth import current_account, require, is_staff

log = logging.getLogger("upi")


class ConnectionManager:
    """Open /ws/alerts sockets. The analyze endpoints are sync (they run in a worker thread), so they
    hand the broadcast to the event loop captured at startup with run_coroutine_threadsafe."""

    def __init__(self):
        self.clients: set = set()
        self.loop: Optional[asyncio.AbstractEventLoop] = None

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.clients.add(ws)

    def disconnect(self, ws: WebSocket):
        self.clients.discard(ws)

    async def broadcast(self, msg: dict):
        for ws in list(self.clients):
            try:
                await ws.send_json(msg)
            except Exception:                            # noqa: BLE001 - a dead socket is just dropped
                self.disconnect(ws)

    def publish(self, msg: dict):
        """Called from sync code. Never raises: a broken socket must not break an analyze request."""
        try:
            if self.loop and self.clients:
                asyncio.run_coroutine_threadsafe(self.broadcast(msg), self.loop)
        except Exception as e:                           # noqa: BLE001
            log.warning("alert broadcast failed: %s", e)


manager = ConnectionManager()
ALERT_BANDS = {"Medium", "High", "Critical"}


@asynccontextmanager
async def lifespan(_app):
    manager.loop = asyncio.get_running_loop()
    if os.environ.get("FEATURE_STORE_PRELOAD", "1") != "0":
        features.ensure_loaded()                         # dataset history -> live feature store (background)
    yield


app = FastAPI(title="PayShield API", version="0.5.0", lifespan=lifespan)
USER, ANALYST, ADMIN = Depends(require("user")), Depends(require("analyst")), Depends(require("admin"))
# The Vite dev server (port 5173) may be opened from another device on the network, e.g. http://<laptop-ip>:5173
app.add_middleware(CORSMiddleware, allow_origin_regex=r"https?://[^/]+:5173",
                   allow_methods=["*"], allow_headers=["*"])


def _alert(result: AnalyzeResponse, sms_text: str, payee: Optional[str], created_at) -> dict:
    cat = result.category or {}
    return AlertMessage(pred_id=result.id, created_at=created_at.isoformat(), risk_band=result.risk_band,
                        severity=result.severity or result.risk_band, risk_score=result.risk_score,
                        mode=result.mode, category=cat.get("primary"), category_name=cat.get("primary_name"),
                        sms_preview=(sms_text or "")[:80], payee_vpa=payee).model_dump()


def _payer(u: dict, requested: Optional[str]) -> Optional[str]:
    """Payer id used for the live features. A user always checks as their own linked UPI user id (if set);
    analysts and admins may check as any user (demo payments on the dashboard)."""
    return (requested or u.get("upi_user_id") or None) if is_staff(u) else (u.get("upi_user_id") or requested)


def _owned(pred_id: str, u: dict):
    """404 unless the check exists and is this account's (analysts and admins see every check)."""
    o = storage.owner(pred_id)
    if o is None or (not is_staff(u) and o != u["account_id"]):
        raise HTTPException(status_code=404, detail="unknown pred_id")


def _store(result: AnalyzeResponse, *, mode, sms_text, user_id, payee, features, t0, txn_id=None, account=None):
    """Saves the prediction with its feature snapshot, SHAP reasons and (for 7 days) the raw SMS,
    then pushes Medium-or-higher checks to the live alerts page."""
    result.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    created_at = storage.save_prediction(result.id, result.model_dump(), mode=mode, user_id=user_id, payee=payee,
                                         features=features, sms_text=sms_text, txn_id=txn_id,
                                         latency_ms=result.latency_ms,
                                         account_id=(account or {}).get("account_id"))
    if result.risk_band in ALERT_BANDS or result.severity in ALERT_BANDS:
        try:
            manager.publish(_alert(result, sms_text, payee, created_at or storage.now()))
        except Exception as e:                           # noqa: BLE001
            log.warning("could not build alert: %s", e)
    return result


def _graph_factor(graph: dict) -> list:
    """The graph model's reason line, appended after the SHAP reasons (and after the fraud type is chosen, so the
    categoriser's SHAP fallback sees the same reasons as before)."""
    text = graph_service.reason(graph)
    return [Factor(feature="graphsage", impact=graph["contribution"], description=text)] if text else []


@app.get("/api/health")
def health():
    return {"status": "ok", "models_loaded": SERVICE.ready, "error": SERVICE.error or None,
            "graph_evidence": graph_service.EVENTS is not None,
            "categorizer_models": sorted(category_service.MODELS), "categorizer_error": category_service.ERROR or None, "graph_importance": graph_service.HAS_IMPORTANCE, "graph_importance_error": graph_service.IMPORTANCE_ERROR or None,
            "storage": storage.info(), "precheck": precheck_service.info(), "graph_score": graph_service.graph_info(),
            "config": os.environ["UPI_CONFIG"], "auth": auth.info(),
            "sms_model": (SERVICE.sms or {}).get("version", "xgboost-text-v1") if SERVICE.ready else None,
            "model_version": "xgboost-text+full" if SERVICE.ready else RULE_VERSION}


@app.get("/api/drift")
def drift_report(limit: int = 500, _u: dict = ANALYST):
    """PSI per feature and of the XGBoost precheck score: the last `limit` stored checks vs the live model's
    validation days (reference from `python ml/retrain.py --reference`). Levels: stable < 0.10 <= warning < 0.25 <= drift."""
    return precheck_service.drift_report(limit)


@app.post("/api/analyze-sms", response_model=AnalyzeResponse)
def analyze_sms(req: SMSRequest, u: dict = USER):
    t0 = time.perf_counter()
    if not req.sms_text.strip():
        raise HTTPException(status_code=422, detail="sms_text is empty")
    parsed = parse_sms(req.sms_text)
    pred_id = storage.new_pred_id()
    if SERVICE.ready:
        X = SERVICE.text_features(req.sms_text, parsed)      # v1 features: still used by the fraud-type classifier
        if SERVICE.sms is not None:                          # SMS checker v2 (message-level, docs/results_sms_v2.md)
            p, factors, base, band, _, _safe = SERVICE.analyze_sms_v2(req.sms_text, parsed, req.sender_header)
            version = SERVICE.sms.get("version", "xgb-sms-v2")
        else:
            p, factors, base, band, _ = SERVICE.analyze_text(req.sms_text, parsed)
            version = "xgboost-text-v1"
        cat = category_service.classify("text", X, req.sms_text, parsed.contains_url_or_phone, req.sender_header,
                                        [f for f in factors if f.feature != "safe_pattern"], band, parsed.txn_type)
        result = AnalyzeResponse(id=pred_id, mode="text_only", risk_score=round(p, 3), risk_band=band,
                                 parsed=parsed, top_factors=factors, base_value=base, graph_evidence=None,
                                 model_version=version, payee_reputation=storage.entity_risk(parsed.vpa),
                                 **cat)
        features = X.iloc[0].to_dict()
    else:                                                  # fallback so the demo never dies
        score, factors = score_sms(parsed, req.sms_text)
        result = AnalyzeResponse(id=pred_id, risk_score=score, risk_band=rule_band(score), parsed=parsed,
                                 top_factors=factors, explanation_method="rules (models not loaded)",
                                 model_version=RULE_VERSION, payee_reputation=storage.entity_risk(parsed.vpa))
        features = {}
    return _store(result, mode="text_only", sms_text=req.sms_text, user_id=_payer(u, req.user_id), payee=parsed.vpa,
                  features=features, t0=t0, account=u)


@app.get("/api/samples")
def samples(_u: dict = ANALYST):
    if not SERVICE.ready:
        raise HTTPException(status_code=503, detail=f"models not loaded: {SERVICE.error}")
    return SERVICE.samples()


@app.get("/api/analyze-txn/{txn_id}", response_model=AnalyzeResponse)
def analyze_txn(txn_id: str, importance: bool = False, u: dict = ANALYST):
    """Full-context check of a stored transaction. GraphSAGE edge importance is left out (it is slow); the graph
    view asks GET /api/graph-importance/{txn_id}. importance=true puts it inline, as before."""
    t0 = time.perf_counter()
    if not SERVICE.ready:
        raise HTTPException(status_code=503, detail=f"models not loaded: {SERVICE.error}")
    out = SERVICE.analyze_txn(txn_id)
    if out is None:
        raise HTTPException(status_code=404, detail="unknown txn_id")
    (p, factors, base, band, _), r = out
    parsed = parse_sms(r.sms_text)
    X = SERVICE.feat.loc[[txn_id]]
    payee = None if r.receiver_vpa != r.receiver_vpa else r.receiver_vpa          # NaN check
    g = graph_service.graph_score(r.user_id, payee, r.device_id, float(r.amount), r.timestamp)
    fused = graph_service.fuse("full", p, g, "xgboost-full-v1")
    graph = {"graphsage_prob": g["graphsage_prob"],
             "xgb_score": round(p, 3), "fused": fused is not None, "weight_xgb": fused["w"] if fused else None,
             "model_version": fused["version"] if fused else "xgboost-full-v1", "reason": g.get("reason"),
             "known_nodes": g.get("known"), "contribution": graph_service.contribution(p, g, fused)}
    if fused:
        p, band = fused["score"], graph_service.band(fused["score"], fused["thresholds"])
    cat = category_service.classify("full", X, r.sms_text, parsed.contains_url_or_phone,
                                    r.sender_header, factors, band, parsed.txn_type)
    result = AnalyzeResponse(id=storage.new_pred_id(), mode="full_context", risk_score=round(p, 3), risk_band=band,
                             parsed=parsed, top_factors=factors + _graph_factor(graph), base_value=base,
                             graph_evidence=graph_service.evidence_for_txn(txn_id, importance),
                             model_version=graph["model_version"], graph_score=graph,
                             ground_truth={"is_fraud": int(r.is_fraud), "scenario": r.fraud_scenario,
                                           "user_id": r.user_id, "receiver_vpa": payee},
                             payee_reputation=storage.entity_risk(payee), **cat)
    return _store(result, mode="full_context", sms_text=r.sms_text, user_id=r.user_id, payee=payee,
                  features=X.iloc[0][SERVICE.full["features"]].to_dict(), t0=t0, txn_id=txn_id, account=u)


@app.get("/api/graph-importance/{txn_id}")
def graph_importance(txn_id: str, _u: dict = ANALYST):
    """GraphSAGE edge importance for the graph view of one transaction (computed on request, cached)."""
    out = graph_service.importance_for_txn(txn_id)
    if out is None:
        raise HTTPException(status_code=404, detail="unknown txn_id")
    return out


# ---------------- pre-payment check (Phase 3 + 4) ----------------
@app.post("/api/precheck", response_model=AnalyzeResponse)
def precheck(req: PrecheckIn, u: dict = USER):
    """Score a payment BEFORE the PIN: payment details + live history and graph features from the Redis feature
    store -> calibrated risk, SHAP reasons, fraud type and advice. The phone app should fail open: if this does
    not answer within ~1 s, warn "couldn't verify" and let the user continue."""
    t0 = time.perf_counter()
    if not precheck_service.READY:
        raise HTTPException(status_code=503, detail=f"precheck model not loaded: {precheck_service.ERROR}")
    if not features.ready():
        raise HTTPException(status_code=503, detail=f"feature store {features.STATUS['state']}, try again shortly",
                            headers={"Retry-After": "5"})
    if "@" not in req.payee_vpa:
        raise HTTPException(status_code=422, detail="payee_vpa is not a UPI id")
    pred_id = storage.new_pred_id()
    payer = _payer(u, req.user_id)
    if not payer:
        raise HTTPException(status_code=422, detail="no user id: set your UPI user id in your account")
    p, risk_band, factors, base, feats, graph = precheck_service.score(
        user_id=payer, payee=req.payee_vpa.strip().lower(), amount=req.amount, channel=req.channel,
        app=req.app, device_id=req.device_id, user_vpa=req.user_vpa, ts=req.timestamp or datetime.now(),
        record=req.record, txn_id=pred_id, defer=req.defer_record)
    text = req.text or ""
    parsed = parse_sms(text) if text else ParsedSMS()
    parsed = ParsedSMS(amount=req.amount, vpa=req.payee_vpa, txn_type="payment",
                       contains_url_or_phone=parsed.contains_url_or_phone, urgency_score=parsed.urgency_score)
    rule_text = text + (" collect request" if req.channel == "collect" else "")   # collect channel -> C1 rule
    X = pd.DataFrame([feats])
    cat = category_service.classify("precheck", X, rule_text, parsed.contains_url_or_phone, None, factors,
                                    risk_band, parsed.txn_type)
    result = AnalyzeResponse(id=pred_id, mode="precheck", risk_score=p, risk_band=risk_band, parsed=parsed,
                             top_factors=factors + _graph_factor(graph), base_value=base,
                             model_version=graph["model_version"], graph_score=graph,
                             payee_reputation=storage.entity_risk(req.payee_vpa), **cat)
    summary = f"{req.channel} payment Rs {req.amount:,.0f} to {req.payee_vpa}" + (f": {text}" if text else "")
    return _store(result, mode="precheck", sms_text=summary, user_id=payer, payee=req.payee_vpa,
                  features=feats, t0=t0, account=u)


# ---------------- feedback and reports (Phase 6) ----------------
@app.post("/api/feedback")
def feedback(fb: FeedbackIn, u: dict = USER):
    """Was the warning right, and which fraud type was it really? Attaches a label to the prediction.
    Users label their own checks; analysts label any check (source "analyst")."""
    _owned(fb.pred_id, u)
    data = fb.model_dump(exclude={"pred_id"})
    if not is_staff(u) and data["source"] in ("analyst", "bank", "system"):
        data["source"] = "user"
    data["account_id"] = u.get("account_id")
    doc = storage.save_feedback(fb.pred_id, data)
    if doc is None:
        raise HTTPException(status_code=404, detail="unknown pred_id")
    return {"status": "saved", "pred_id": fb.pred_id, "label": fb.label}


@app.post("/api/report-vpa")
def report_vpa(req: ReportVpaIn, u: dict = USER):
    """Report a payee: raises its report count and lowers its reputation straight away."""
    if "@" not in req.vpa:
        raise HTTPException(status_code=422, detail="not a UPI id")
    return {"status": "reported", "entity": storage.report_vpa(req.vpa, req.reason, _payer(u, req.user_id))}


@app.get("/api/entity/{vpa}/risk")
def entity_risk(vpa: str, _u: dict = USER):
    e = storage.entity_risk(vpa)
    if e is None:
        return {"vpa": vpa, "known": False, "reputation": 1.0, "reports": 0, "confirmed_fraud": 0}
    return {"vpa": vpa, "known": True, **e}


@app.patch("/api/predictions/{pred_id}/action")
@app.post("/api/predictions/{pred_id}/action")    # POST too: Android's HttpURLConnection cannot send PATCH
def prediction_action(pred_id: str, req: ActionIn, u: dict = USER):
    """What the user did after the warning (cancelled, paid anyway, ...)."""
    _owned(pred_id, u)
    if not storage.set_action(pred_id, req.action):
        raise HTTPException(status_code=404, detail="unknown pred_id")
    recorded = None
    if req.action in ("paid", "paid_anyway"):          # a check with defer_record: the payment now enters the history
        recorded = features.commit(pred_id)
    elif req.action == "cancelled":
        features.drop(pred_id)
        recorded = False
    return {"status": "saved", "pred_id": pred_id, "action": req.action, "recorded_in_history": recorded}


@app.get("/api/predictions/{pred_id}")
def prediction(pred_id: str, u: dict = USER):
    _owned(pred_id, u)
    p = storage.get_prediction(pred_id)
    if p is None:
        raise HTTPException(status_code=404, detail="unknown pred_id")
    return p


@app.delete("/api/users/{user_id}/data")
def delete_my_data(user_id: str, _u: dict = ADMIN):
    """Admin: removes every stored check, explanation, feedback and SMS of a dataset user id, and the user's
    history in the live feature store. Users delete their own data with DELETE /api/auth/me."""
    return {"status": "deleted", "removed": storage.delete_user_data(user_id),
            "feature_store": features.forget_user(user_id)}


# ---------------- history and stats ----------------
@app.get("/api/history")
def history(limit: int = 20, level: Optional[str] = None, unlabelled: bool = False, category: Optional[str] = None,
            date_from: Optional[str] = None, date_to: Optional[str] = None, mode: Optional[str] = None,
            mine: bool = False, u: dict = USER):
    """level: Low / Medium / High, or several with commas (Medium,High). category: C1-C9.
    date_from / date_to: ISO dates (date_to includes that whole day). mode: text_only / full_context.
    Users get only their own checks; analysts get every check (mine=true: only their own)."""
    only = u.get("account_id") if (mine or not is_staff(u)) else None
    try:
        return storage.history(limit=limit, level=level, unlabelled=unlabelled, category=category,
                               date_from=date_from, date_to=date_to, mode=mode, account_id=only)
    except ValueError:
        raise HTTPException(status_code=422, detail="date_from / date_to must be ISO dates (YYYY-MM-DD)")


@app.get("/api/history/{item_id}")
def history_item(item_id: str, u: dict = USER):
    _owned(item_id, u)
    h = storage.history_item(item_id)
    if h is None:
        raise HTTPException(status_code=404, detail="not found")
    return h


@app.get("/api/graph/{vpa}")
def graph_evidence(vpa: str, optional: bool = False, _u: dict = ANALYST):
    """optional=true: answer 200 with null (not 404) when the VPA is not in the data - for the graph page."""
    ev = graph_service.evidence_for_vpa(vpa)
    if ev is None:
        if optional:
            return None
        raise HTTPException(status_code=404, detail="no payments to this VPA in the data")
    for n in ev["nodes"]:                                # mark payees that users reported / confirmed as fraud
        e = storage.entity_risk(n["id"]) if n["type"] == "vpa" else None
        n["suspicious"] = bool(e and (e["reports"] > 0 or e["confirmed_fraud"] > 0))
    return ev


@app.get("/api/stats")
def stats(_u: dict = ANALYST):
    return storage.stats()


# ---------------- dashboard (Phase 7.1) ----------------
@app.get("/api/trends")
def trends(days: int = 30, _u: dict = ANALYST):
    """Per day: checks by risk level, by fraud type (C1-C9) and feedback labels. [] when empty."""
    return storage.trends(days=days)


@app.get("/api/models")
def models(_u: dict = ANALYST):
    """Offline metrics from docs/results_*.{csv,md} plus how many stored checks each model version made."""
    return {"risk_models": results_service.risk_models(), "categorizer": results_service.categorizer(),
            "predictions_per_version": storage.predictions_per_model()}


@app.websocket("/ws/alerts")
async def ws_alerts(ws: WebSocket, token: Optional[str] = None):
    """Live feed of every Medium / High / Critical check (see AlertMessage in schemas.py). Analysts only;
    browsers cannot send headers on a WebSocket, so the sign-in token comes as ?token=."""
    u = auth.ws_account(token)
    if not u or not is_staff(u):
        await ws.close(code=1008)                        # policy violation: not signed in as analyst
        return
    manager.loop = manager.loop or asyncio.get_running_loop()
    await manager.connect(ws)
    try:
        while True:
            await ws.receive_text()                      # clients may send pings; we only push
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        manager.disconnect(ws)


# ---------------- accounts (services/auth.py) ----------------
@app.post("/api/auth/register")
def register(req: RegisterIn, user_agent: Optional[str] = Header(None)):
    """Create an account and sign in. The first account ever created becomes admin."""
    return auth.register(req.email, req.password, req.name, req.upi_user_id, req.device_id, user_agent)


@app.post("/api/auth/login")
def login(req: LoginIn, user_agent: Optional[str] = Header(None)):
    """Sign in: returns a token for the Authorization: Bearer header. 5 wrong passwords lock the email 15 min."""
    return auth.login(req.email, req.password, user_agent)


@app.post("/api/auth/logout")
def logout(token: Optional[str] = Depends(auth.bearer)):
    if token:
        auth.logout(token)
    return {"status": "signed out"}


@app.get("/api/auth/me")
def me(u: dict = Depends(current_account)):
    return auth.public(u)


@app.patch("/api/auth/me")
@app.post("/api/auth/me")                              # POST too, for Android's HttpURLConnection
def update_me(req: ProfileIn, u: dict = USER):
    return auth.update_profile(u, req.name, req.upi_user_id, req.device_id)


@app.post("/api/auth/password")
def change_password(req: PasswordIn, u: dict = USER, token: Optional[str] = Depends(auth.bearer)):
    """Change the password; every other signed-in device is signed out."""
    auth.change_password(u, req.old_password, req.new_password, token or "")
    return {"status": "password changed"}


@app.delete("/api/auth/me")
def delete_me(u: dict = USER):
    """'Delete my account and data': the account, its sessions and every check, explanation, feedback and SMS,
    and the linked UPI user's history in the live feature store."""
    if not u.get("account_id"):
        raise HTTPException(status_code=400, detail="no account (AUTH=off)")
    upi = u.get("upi_user_id")
    out = {"status": "deleted", "removed": auth.delete_account(u)}
    if upi:
        out["feature_store"] = features.forget_user(upi)
    return out


@app.get("/api/admin/users")
def admin_users(_u: dict = ADMIN):
    return auth.list_users()


@app.patch("/api/admin/users/{account_id}")
def admin_update_user(account_id: str, req: AdminUserIn, u: dict = ADMIN):
    """Change an account's role (user / analyst / admin) or disable it (its sessions end at once)."""
    return auth.admin_update(account_id, req.role, req.active, u)


# ---- built dashboard (frontend/dist) on the same address as the API ----
# After `npm run build` in frontend/, http://<server>:8000/ shows the dashboard, so a phone (or the Android
# app's Dashboard screen) needs only the one server address. Defined last, so every /api route above wins.
DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


@app.get("/{path:path}", include_in_schema=False)
def dashboard(path: str):
    if path.startswith(("api/", "ws/")) or not DIST.is_dir():
        raise HTTPException(404, "Not found" if DIST.is_dir() else "Dashboard not built: run `npm run build` in frontend/")
    f = (DIST / path).resolve()
    if path and f.is_file() and DIST in f.parents:
        return FileResponse(f)
    return FileResponse(DIST / "index.html")             # client-side routes such as /alerts or /history

