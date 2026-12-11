// All backend calls live here, so URLs are changed in ONE place.
const BASE = "http://127.0.0.1:8000";

async function send(method, path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`Server error ${res.status}`);
  return res.json();
}

async function get(path) {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) throw new Error(`Server error ${res.status}`);
  return res.json();
}

export async function analyzeSms(smsText) {
  const res = await fetch(`${BASE}/api/analyze-sms`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sms_text: smsText }),
  });
  if (!res.ok) throw new Error(`Server error ${res.status}`);
  return res.json();
}

export const analyzeTxn = (txnId) => get(`/api/analyze-txn/${txnId}`);
// GraphSAGE edge importance for the graph view (slow, so not part of the check; computed on request).
export const getGraphImportance = (txnId) => get(`/api/graph-importance/${encodeURIComponent(txnId)}`);
// Check a payment BEFORE the PIN. 503 = feature store still loading after a restart (retry in a few seconds).
export async function precheck(payment) {
  const res = await fetch(`${BASE}/api/precheck`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payment),
  });
  if (res.status === 503) throw new Error("loading");
  if (!res.ok) throw new Error(`Server error ${res.status}`);
  return res.json();
}
export const getSamples = () => get("/api/samples");
// filters: {limit, level ("Medium" or "Medium,High"), category, date_from, date_to, mode, unlabelled}
export const getHistory = (filters = { limit: 10 }) => {
  const q = new URLSearchParams();
  Object.entries(filters).forEach(([k, v]) => { if (v !== "" && v != null && v !== false) q.set(k, v); });
  return get(`/api/history?${q}`);
};
export const getHistoryItem = (predId) => get(`/api/history/${encodeURIComponent(predId)}`);
export const sendFeedback = (predId, label, trueCategory) =>
  send("POST", "/api/feedback", { pred_id: predId, label, true_category: trueCategory || null });
export const reportVpa = (vpa, reason) => send("POST", "/api/report-vpa", { vpa, reason });
export const recordAction = (predId, action) => send("PATCH", `/api/predictions/${predId}/action`, { action });

// ---------------- dashboard (Phase 7.1) ----------------
export const ALERTS_WS_URL = BASE.replace(/^http/, "ws") + "/ws/alerts";
export const labelCase = (predId, label, trueCategory) =>
  send("POST", "/api/feedback", { pred_id: predId, label, true_category: trueCategory || null,
                                   source: "analyst", confidence: "confirmed" });
// Resolves to null when the payee is not in the transaction data.
export const getGraph = (vpa) => get(`/api/graph/${encodeURIComponent(vpa)}?optional=true`);
export const getEntityRisk = (vpa) => get(`/api/entity/${encodeURIComponent(vpa)}/risk`);
export const getTrends = (days = 30) => get(`/api/trends?days=${days}`);
export const getModels = () => get("/api/models");
export const getHealth = () => get("/api/health");
