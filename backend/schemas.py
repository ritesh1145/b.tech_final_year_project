"""Request/response shapes. These are the CONTRACT between backend, ML and frontend."""
from typing import List, Optional
from pydantic import BaseModel


class SMSRequest(BaseModel):
    sms_text: str
    sender_header: Optional[str] = None   # e.g. "AD-HDFCBK" (optional)


class ParsedSMS(BaseModel):
    amount: Optional[float] = None
    vpa: Optional[str] = None
    txn_type: str = "unknown"             # debit / credit / request / alert / unknown
    contains_url_or_phone: int = 0
    urgency_score: int = 1


class Factor(BaseModel):
    feature: str
    impact: float                         # + pushes risk up, - pushes it down
    description: str


class AnalyzeResponse(BaseModel):
    id: int
    mode: str = "text_only"               # text_only | full_context
    base_value: Optional[float] = None    # SHAP base value (log-odds)
    explanation_method: str = "SHAP (TreeExplainer)"
    ground_truth: Optional[dict] = None   # demo only: real label of a sample transaction
    risk_score: float
    risk_band: str                        # Low / Medium / High
    parsed: ParsedSMS
    top_factors: List[Factor]
    graph_evidence: Optional[dict] = None  # filled once GraphSAGE exists
    model_version: str
    stage: Optional[str] = None           # pre_payment | post_payment
    severity: Optional[str] = None        # Low / Medium / High / Critical (Critical = High after payment)
    category: Optional[dict] = None       # fraud type C1-C9, only for Medium or higher
    advice: Optional[dict] = None         # playbook text (en / hi) and actions
