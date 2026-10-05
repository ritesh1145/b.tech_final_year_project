"""
UPI Fraud XAI - backend skeleton.
Run (from the backend folder):  uvicorn main:app --reload
Docs UI:                        http://127.0.0.1:8000/docs
"""
from collections import Counter
from typing import Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from schemas import SMSRequest, AnalyzeResponse
from services.sms_parser import parse_sms
from services.scoring import score_sms, band, MODEL_VERSION

app = FastAPI(title="UPI Fraud XAI API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])

HISTORY: List[dict] = []      # in-memory for now; replaced by MongoDB later


@app.get("/api/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/api/analyze-sms", response_model=AnalyzeResponse)
def analyze_sms(req: SMSRequest):
    if not req.sms_text.strip():
        raise HTTPException(status_code=422, detail="sms_text is empty")
    parsed = parse_sms(req.sms_text)
    score, factors = score_sms(parsed, req.sms_text)
    result = AnalyzeResponse(id=len(HISTORY) + 1, risk_score=score, risk_band=band(score),
                             parsed=parsed, top_factors=factors, graph_evidence=None,
                             model_version=MODEL_VERSION)
    HISTORY.append({**result.dict(), "sms_text": req.sms_text})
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
    # TODO (Pareekshit): return neighbours / payers / shared devices for this VPA
    return {"vpa": vpa, "status": "not implemented yet", "nodes": [], "edges": []}


@app.get("/api/stats")
def stats():
    c: Dict[str, int] = Counter(h["risk_band"] for h in HISTORY)
    return {"total": len(HISTORY), "by_band": dict(c)}
