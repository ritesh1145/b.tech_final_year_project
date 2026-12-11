// All backend calls live here, so URLs are changed in ONE place.
// Served by the backend itself (port 8000, also inside the Android app): same address.
// Vite dev server (port 5173): the backend on the same machine, also when opened from a phone as http://<laptop-ip>:5173.
const BASE = import.meta.env.VITE_API_BASE
  ?? (window.location.port === "5173" ? `${window.location.protocol}//${window.location.hostname}:8000` : window.location.origin);

// ---------------- sign-in token ----------------
const TOKEN_KEY = "payshield_token";
// The Android app opens the dashboard as <server>/#token=..., so the app's sign-in carries over.
const fromApp = new URLSearchParams(window.location.hash.slice(1)).get("token");
if (fromApp) {
  localStorage.setItem(TOKEN_KEY, fromApp);
  history.replaceState(null, "", window.location.pathname + window.location.search);
}
export const getToken = () => localStorage.getItem(TOKEN_KEY);
export const setToken = (t) => (t ? localStorage.setItem(TOKEN_KEY, t) : localStorage.removeItem(TOKEN_KEY));
export const SIGNED_OUT = "payshield:signed-out";

async function request(method, path, body) {
  const headers = {};
  const t = getToken();
  if (t) headers.Authorization = `Bearer ${t}`;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const res = await fetch(`${BASE}${path}`, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  if (res.status === 401 && !path.startsWith("/api/auth/login")) {
    setToken(null);
    window.dispatchEvent(new Event(SIGNED_OUT));
  }
  if (!res.ok) {
    let detail = "";
    try { detail = (await res.json()).detail; } catch { /* not JSON */ }
    const e = new Error(typeof detail === "string" && detail ? detail : `Server error ${res.status}`);
    e.status = res.status;
    throw e;
  }
  return res.json();
}
const send = (method, path, body) => request(method, path, body);
const get = (path) => request("GET", path);

// ---------------- accounts ----------------
export const register = (data) => request("POST", "/api/auth/register", data);
export const login = (email, password) => request("POST", "/api/auth/login", { email, password });
export const logout = () => request("POST", "/api/auth/logout").catch(() => {}).finally(() => setToken(null));
export const getMe = () => get("/api/auth/me");
export const updateMe = (data) => send("PATCH", "/api/auth/me", data);
export const changePassword = (old_password, new_password) => send("POST", "/api/auth/password", { old_password, new_password });
export const deleteMe = () => send("DELETE", "/api/auth/me");
export const listUsers = () => get("/api/admin/users");
export const updateUser = (id, data) => send("PATCH", `/api/admin/users/${encodeURIComponent(id)}`, data);

export const analyzeSms = (smsText) => send("POST", "/api/analyze-sms", { sms_text: smsText });

export const analyzeTxn = (txnId) => get(`/api/analyze-txn/${txnId}`);
// GraphSAGE edge importance for the graph view (slow, so not part of the check; computed on request).
export const getGraphImportance = (txnId) => get(`/api/graph-importance/${encodeURIComponent(txnId)}`);
// Check a payment BEFORE the PIN. 503 = feature store still loading after a restart (retry in a few seconds).
export const precheck = (payment) => send("POST", "/api/precheck", payment).catch((e) => {
  if (e.status === 503) throw new Error("loading");
  throw e;
});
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
// Browsers cannot send headers on a WebSocket, so the token goes in the query string.
export const alertsWsUrl = () => `${BASE.replace(/^http/, "ws")}/ws/alerts?token=${encodeURIComponent(getToken() || "")}`;
export const labelCase = (predId, label, trueCategory) =>
  send("POST", "/api/feedback", { pred_id: predId, label, true_category: trueCategory || null,
                                   source: "analyst", confidence: "confirmed" });
// Resolves to null when the payee is not in the transaction data.
export const getGraph = (vpa) => get(`/api/graph/${encodeURIComponent(vpa)}?optional=true`);
export const getEntityRisk = (vpa) => get(`/api/entity/${encodeURIComponent(vpa)}/risk`);
export const getTrends = (days = 30) => get(`/api/trends?days=${days}`);
export const getModels = () => get("/api/models");
export const getHealth = () => get("/api/health");
