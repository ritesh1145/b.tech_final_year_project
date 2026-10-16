"""
UPI Fraud XAI - backend.
Run (from the backend folder):  uvicorn main:app --reload      Docs: http://127.0.0.1:8000/docs
"""
from collections import Counter
from typing import Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from schemas import SMSRequest, AnalyzeResponse
from services.sms_parser import parse_sms
from services.scoring import score_sms, band as rule_band, MODEL_VERSION as RULE_VERSION
from services.ml_service import SERVICE
from services import graph_service, category_service

app = FastAPI(title="UPI Fraud XAI API", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])

HISTORY: List[dict] = []      # in-memory for now; replaced by a database later


def _store(result: AnalyzeResponse, sms_text: str):
    HISTORY.append({**result.model_dump(), "sms_text": sms_text})


@app.get("/api/health")
def health():
    return {"status": "ok", "models_loaded": SERVICE.ready, "error": SERVICE.error or None,
            "graph_evidence": graph_service.EVENTS is not None,
            "categorizer_models": sorted(category_service.MODELS), "categorizer_error": category_service.ERROR or None, "graph_importance": graph_service.HAS_IMPORTANCE,
            "model_version": "xgboost-text+full" if SERVICE.ready else RULE_VERSION}


@app.post("/api/analyze-sms", response_model=AnalyzeResponse)
def analyze_sms(req: SMSRequest):
    if not req.sms_text.strip():
        raise HTTPException(status_code=422, detail="sms_text is empty")
    parsed = parse_sms(req.sms_text)
    if SERVICE.ready:
        p, factors, base, band, _ = SERVICE.analyze_text(req.sms_text, parsed)
        cat = category_service.classify("text", SERVICE.text_features(req.sms_text, parsed), req.sms_text,
                                        parsed.contains_url_or_phone, req.sender_header, factors, band,
                                        parsed.txn_type)
        result = AnalyzeResponse(id=len(HISTORY) + 1, mode="text_only", risk_score=round(p, 3), risk_band=band,
                                 parsed=parsed, top_factors=factors, base_value=base, graph_evidence=None,
                                 model_version="xgboost-text-v1", **cat)
    else:                                                  # fallback so the demo never dies
        score, factors = score_sms(parsed, req.sms_text)
        result = AnalyzeResponse(id=len(HISTORY) + 1, risk_score=score, risk_band=rule_band(score), parsed=parsed,
                                 top_factors=factors, explanation_method="rules (models not loaded)",
                                 model_version=RULE_VERSION)
    _store(result, req.sms_text)
    return result


@app.get("/api/samples")
def samples():
    if not SERVICE.ready:
        raise HTTPException(status_code=503, detail=f"models not loaded: {SERVICE.error}")
    return SERVICE.samples()


@app.get("/api/analyze-txn/{txn_id}", response_model=AnalyzeResponse)
def analyze_txn(txn_id: str):
    if not SERVICE.ready:
        raise HTTPException(status_code=503, detail=f"models not loaded: {SERVICE.error}")
    out = SERVICE.analyze_txn(txn_id)
    if out is None:
        raise HTTPException(status_code=404, detail="unknown txn_id")
    (p, factors, base, band, _), r = out
    parsed = parse_sms(r.sms_text)
    cat = category_service.classify("full", SERVICE.feat.loc[[txn_id]], r.sms_text, parsed.contains_url_or_phone,
                                    r.sender_header, factors, band, parsed.txn_type)
    result = AnalyzeResponse(id=len(HISTORY) + 1, mode="full_context", risk_score=round(p, 3), risk_band=band,
                             parsed=parsed, top_factors=factors, base_value=base,
                             graph_evidence=graph_service.evidence_for_txn(txn_id),
                             model_version="xgboost-full-v1",
                             ground_truth={"is_fraud": int(r.is_fraud), "scenario": r.fraud_scenario,
                                           "user_id": r.user_id, "receiver_vpa": None if r.receiver_vpa != r.receiver_vpa else r.receiver_vpa},
                             **cat)
    _store(result, r.sms_text)
    return result


@app.get("/api/history")
def history(limit: int = 20):
    return list(reversed(HISTORY))[:limit]


@app.get("/api/history/{item_id}")
def history_item(item_id: int):
    for h in HISTORY:
        if h["id"] == item_id:
            return h
    raise HTTPException(status_code=404, detail="not found")


@app.get("/api/graph/{vpa}")
def graph_evidence(vpa: str):
    ev = graph_service.evidence_for_vpa(vpa)
    if ev is None:
        raise HTTPException(status_code=404, detail="no payments to this VPA in the data")
    return ev


@app.get("/api/stats")
def stats():
    c: Dict[str, int] = Counter(h["risk_band"] for h in HISTORY)
    return {"total": len(HISTORY), "by_band": dict(c)}
