"""Request/response shapes. These are the CONTRACT between backend, ML and frontend."""
from typing import List, Literal, Optional
from pydantic import BaseModel


class SMSRequest(BaseModel):
    sms_text: str
    sender_header: Optional[str] = None   # e.g. "AD-HDFCBK" (optional)
    user_id: Optional[str] = None         # who is checking (hashed before storage); optional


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
    id: str                               # pred_id: use it for /api/feedback and /api/predictions/{id}/action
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
    payee_reputation: Optional[dict] = None  # reports / confirmed fraud for this payee from stored feedback
    latency_ms: Optional[float] = None


class FeedbackIn(BaseModel):
    pred_id: str
    label: Literal["fraud", "not_fraud"]
    true_category: Optional[str] = None   # C1-C9 if the user / analyst knows it
    source: Literal["user", "analyst", "bank", "system"] = "user"
    confidence: Literal["confirmed", "likely", "weak"] = "confirmed"
    suggestion_followed: Optional[bool] = None
    outcome: Optional[str] = None         # e.g. loss_avoided, money_recovered, money_lost


class ReportVpaIn(BaseModel):
    vpa: str
    reason: Optional[str] = None
    user_id: Optional[str] = None


class AlertMessage(BaseModel):
    """One message on /ws/alerts: a Medium / High / Critical check, small enough for a live list."""
    pred_id: str
    created_at: str
    risk_band: str
    severity: Optional[str] = None
    risk_score: float
    mode: Optional[str] = None
    category: Optional[str] = None        # C1-C9
    category_name: Optional[str] = None
    sms_preview: str = ""                 # first 80 characters
    payee_vpa: Optional[str] = None


class ActionIn(BaseModel):
    action: Literal["cancelled", "paid_anyway", "ignored", "reported"]
