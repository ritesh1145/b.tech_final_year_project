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
export const getSamples = () => get("/api/samples");
export const getHistory = () => get("/api/history?limit=10");
export const sendFeedback = (predId, label, trueCategory) =>
  send("POST", "/api/feedback", { pred_id: predId, label, true_category: trueCategory || null });
export const reportVpa = (vpa, reason) => send("POST", "/api/report-vpa", { vpa, reason });
export const recordAction = (predId, action) => send("PATCH", `/api/predictions/${predId}/action`, { action });
