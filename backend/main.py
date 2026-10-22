"""
UPI Fraud XAI - backend.
Run (from the backend folder):  uvicorn main:app --reload      Docs: http://127.0.0.1:8000/docs
Storage: MongoDB from docker-compose.yml (docker compose up -d); falls back to in-memory if it is not running.
"""
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from schemas import ActionIn, AnalyzeResponse, FeedbackIn, ReportVpaIn, SMSRequest
from services.sms_parser import parse_sms
from services.scoring import score_sms, band as rule_band, MODEL_VERSION as RULE_VERSION
from services.ml_service import SERVICE
from services import graph_service, category_service, storage

app = FastAPI(title="UPI Fraud XAI API", version="0.3.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


def _store(result: AnalyzeResponse, *, mode, sms_text, user_id, payee, features, t0, txn_id=None):
    """Saves the prediction with its feature snapshot, SHAP reasons and (for 7 days) the raw SMS."""
    result.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    storage.save_prediction(result.id, result.model_dump(), mode=mode, user_id=user_id, payee=payee,
                            features=features, sms_text=sms_text, txn_id=txn_id, latency_ms=result.latency_ms)
    return result


@app.get("/api/health")
def health():
    return {"status": "ok", "models_loaded": SERVICE.ready, "error": SERVICE.error or None,
            "graph_evidence": graph_service.EVENTS is not None,
            "categorizer_models": sorted(category_service.MODELS), "categorizer_error": category_service.ERROR or None, "graph_importance": graph_service.HAS_IMPORTANCE,
            "storage": storage.info(),
            "model_version": "xgboost-text+full" if SERVICE.ready else RULE_VERSION}


@app.post("/api/analyze-sms", response_model=AnalyzeResponse)
def analyze_sms(req: SMSRequest):
    t0 = time.perf_counter()
    if not req.sms_text.strip():
        raise HTTPException(status_code=422, detail="sms_text is empty")
    parsed = parse_sms(req.sms_text)
    pred_id = storage.new_pred_id()
    if SERVICE.ready:
        X = SERVICE.text_features(req.sms_text, parsed)
        p, factors, base, band, _ = SERVICE.analyze_text(req.sms_text, parsed)
        cat = category_service.classify("text", X, req.sms_text, parsed.contains_url_or_phone, req.sender_header,
                                        factors, band, parsed.txn_type)
        result = AnalyzeResponse(id=pred_id, mode="text_only", risk_score=round(p, 3), risk_band=band,
                                 parsed=parsed, top_factors=factors, base_value=base, graph_evidence=None,
                                 model_version="xgboost-text-v1", payee_reputation=storage.entity_risk(parsed.vpa),
                                 **cat)
        features = X.iloc[0].to_dict()
    else:                                                  # fallback so the demo never dies
        score, factors = score_sms(parsed, req.sms_text)
        result = AnalyzeResponse(id=pred_id, risk_score=score, risk_band=rule_band(score), parsed=parsed,
                                 top_factors=factors, explanation_method="rules (models not loaded)",
                                 model_version=RULE_VERSION, payee_reputation=storage.entity_risk(parsed.vpa))
        features = {}
    return _store(result, mode="text_only", sms_text=req.sms_text, user_id=req.user_id, payee=parsed.vpa,
                  features=features, t0=t0)


@app.get("/api/samples")
def samples():
    if not SERVICE.ready:
        raise HTTPException(status_code=503, detail=f"models not loaded: {SERVICE.error}")
    return SERVICE.samples()


@app.get("/api/analyze-txn/{txn_id}", response_model=AnalyzeResponse)
def analyze_txn(txn_id: str):
    t0 = time.perf_counter()
    if not SERVICE.ready:
        raise HTTPException(status_code=503, detail=f"models not loaded: {SERVICE.error}")
    out = SERVICE.analyze_txn(txn_id)
    if out is None:
        raise HTTPException(status_code=404, detail="unknown txn_id")
    (p, factors, base, band, _), r = out
    parsed = parse_sms(r.sms_text)
    X = SERVICE.feat.loc[[txn_id]]
    cat = category_service.classify("full", X, r.sms_text, parsed.contains_url_or_phone,
                                    r.sender_header, factors, band, parsed.txn_type)
    payee = None if r.receiver_vpa != r.receiver_vpa else r.receiver_vpa          # NaN check
    result = AnalyzeResponse(id=storage.new_pred_id(), mode="full_context", risk_score=round(p, 3), risk_band=band,
                             parsed=parsed, top_factors=factors, base_value=base,
                             graph_evidence=graph_service.evidence_for_txn(txn_id),
                             model_version="xgboost-full-v1",
                             ground_truth={"is_fraud": int(r.is_fraud), "scenario": r.fraud_scenario,
                                           "user_id": r.user_id, "receiver_vpa": payee},
                             payee_reputation=storage.entity_risk(payee), **cat)
    return _store(result, mode="full_context", sms_text=r.sms_text, user_id=r.user_id, payee=payee,
                  features=X.iloc[0][SERVICE.full["features"]].to_dict(), t0=t0, txn_id=txn_id)


# ---------------- feedback and reports (Phase 6) ----------------
@app.post("/api/feedback")
def feedback(fb: FeedbackIn):
    """Was the warning right, and which fraud type was it really? Attaches a label to the prediction."""
    doc = storage.save_feedback(fb.pred_id, fb.model_dump(exclude={"pred_id"}))
    if doc is None:
        raise HTTPException(status_code=404, detail="unknown pred_id")
    return {"status": "saved", "pred_id": fb.pred_id, "label": fb.label}


@app.post("/api/report-vpa")
def report_vpa(req: ReportVpaIn):
    """Report a payee: raises its report count and lowers its reputation straight away."""
    if "@" not in req.vpa:
        raise HTTPException(status_code=422, detail="not a UPI id")
    return {"status": "reported", "entity": storage.report_vpa(req.vpa, req.reason, req.user_id)}


@app.get("/api/entity/{vpa}/risk")
def entity_risk(vpa: str):
    e = storage.entity_risk(vpa)
    if e is None:
        return {"vpa": vpa, "known": False, "reputation": 1.0, "reports": 0, "confirmed_fraud": 0}
    return {"vpa": vpa, "known": True, **e}


@app.patch("/api/predictions/{pred_id}/action")
def prediction_action(pred_id: str, req: ActionIn):
    """What the user did after the warning (cancelled, paid anyway, ...)."""
    if not storage.set_action(pred_id, req.action):
        raise HTTPException(status_code=404, detail="unknown pred_id")
    return {"status": "saved", "pred_id": pred_id, "action": req.action}


@app.get("/api/predictions/{pred_id}")
def prediction(pred_id: str):
    p = storage.get_prediction(pred_id)
    if p is None:
        raise HTTPException(status_code=404, detail="unknown pred_id")
    return p


@app.delete("/api/users/{user_id}/data")
def delete_my_data(user_id: str):
    """'Delete my data': removes every stored check, explanation, feedback and SMS of this user."""
    return {"status": "deleted", "removed": storage.delete_user_data(user_id)}


# ---------------- history and stats ----------------
@app.get("/api/history")
def history(limit: int = 20, level: Optional[str] = None, unlabelled: bool = False):
    return storage.history(limit=limit, level=level, unlabelled=unlabelled)


@app.get("/api/history/{item_id}")
def history_item(item_id: str):
    h = storage.history_item(item_id)
    if h is None:
        raise HTTPException(status_code=404, detail="not found")
    return h


@app.get("/api/graph/{vpa}")
def graph_evidence(vpa: str):
    ev = graph_service.evidence_for_vpa(vpa)
    if ev is None:
        raise HTTPException(status_code=404, detail="no payments to this VPA in the data")
    return ev


@app.get("/api/stats")
def stats():
    return storage.stats()
