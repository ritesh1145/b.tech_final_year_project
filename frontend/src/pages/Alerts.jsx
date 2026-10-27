import { useCallback, useEffect, useRef, useState } from "react";
import { ALERTS_WS_URL, getHistory, getHistoryItem } from "../services/api";
import CaseModal from "../components/CaseModal";
import { BAND_COLORS, CATEGORIES, bandOf, fmtTime, payeeOf } from "../constants";

const RECONNECT_MS = 3000;
const POLL_MS = 5000;
const MAX = 100;

// History row -> the same shape as a /ws/alerts message.
const fromHistory = (h) => ({
  pred_id: h.id, created_at: h.created_at, risk_band: h.risk_band, severity: bandOf(h), risk_score: h.risk_score,
  mode: h.mode, category: h.category && h.category.primary,
  category_name: h.category && (h.category.primary_name || CATEGORIES[h.category.primary]),
  sms_preview: (h.sms_text || "").slice(0, 80), payee_vpa: payeeOf(h),
});

export default function Alerts() {
  const [alerts, setAlerts] = useState([]);
  const [status, setStatus] = useState("connecting");
  const [fresh, setFresh] = useState(new Set());
  const [open, setOpen] = useState(null);
  const [error, setError] = useState("");
  const live = useRef(false);

  // Newest first, no duplicates (the same check can arrive by socket and by polling).
  const merge = useCallback((incoming, markNew) => {
    setAlerts((old) => {
      const seen = new Set(old.map((a) => a.pred_id));
      const add = incoming.filter((a) => !seen.has(a.pred_id));
      if (markNew && add.length) setFresh((f) => new Set([...f, ...add.map((a) => a.pred_id)]));
      return [...add, ...old].sort((a, b) => (a.created_at < b.created_at ? 1 : -1)).slice(0, MAX);
    });
  }, []);

  const poll = useCallback((markNew) =>
    getHistory({ limit: 20, level: "Medium,High" })
      .then((rows) => { setError(""); merge(rows.map(fromHistory), markNew); })
      .catch(() => setError("Backend not reachable.")), [merge]);

  // WebSocket with auto-reconnect every 3 s.
  useEffect(() => {
    let ws, timer, stopped = false;
    const connect = () => {
      setStatus((s) => (s === "connected" ? "reconnecting" : s));
      ws = new WebSocket(ALERTS_WS_URL);
      ws.onopen = () => { live.current = true; setStatus("connected"); poll(true); };
      ws.onmessage = (ev) => { try { merge([JSON.parse(ev.data)], true); } catch { /* ignore bad message */ } };
      ws.onclose = () => {
        live.current = false;
        if (stopped) return;
        setStatus("reconnecting");
        timer = setTimeout(connect, RECONNECT_MS);
      };
      ws.onerror = () => ws.close();
    };
    poll(false);
    connect();
    return () => {
      stopped = true;
      clearTimeout(timer);
      if (!ws) return;
      ws.onclose = ws.onmessage = ws.onerror = null;
      // closing a socket that is still connecting logs a browser warning, so close it once it opens
      if (ws.readyState === WebSocket.CONNECTING) ws.onopen = () => ws.close();
      else ws.close();
    };
  }, [merge, poll]);

  // Fallback: poll /api/history every 5 s while the socket is down.
  useEffect(() => {
    const id = setInterval(() => { if (!live.current) poll(true); }, POLL_MS);
    return () => clearInterval(id);
  }, [poll]);

  const openCase = (a) => getHistoryItem(a.pred_id).then(setOpen).catch(() => setError("Could not load this check."));

  return (
    <div className="page wide">
      <div className="page-head">
        <h1>Live alerts</h1>
        <span className={`status ${status}`}>
          <span className="dot" /> {status === "connected" ? "connected (live)" : `${status}… polling every 5 s`}
        </span>
      </div>
      <p className="muted">Every Medium, High or Critical check appears here as soon as it is scored. Low-risk checks are not shown.</p>
      {error && <p className="error">{error}</p>}
      {alerts.length === 0 && <p className="muted empty">No alerts yet. Analyze a suspicious SMS on the Analyze page.</p>}
      {alerts.map((a) => {
        const sev = a.severity || a.risk_band;
        return (
          <div key={a.pred_id} className={`alert ${fresh.has(a.pred_id) ? "new" : ""}`}
               style={{ borderLeftColor: BAND_COLORS[sev] || "#999" }} onClick={() => openCase(a)}>
            <div className="alert-top">
              <span className="band" style={{ background: BAND_COLORS[sev] || "#999" }}>{sev}</span>
              <b>{(a.risk_score * 100).toFixed(0)}%</b>
              {a.category && <span><span className="ctype">{a.category}</span> {a.category_name}</span>}
              <span className="muted small grow">{a.payee_vpa ? `payee ${a.payee_vpa}` : ""}</span>
              <span className="muted small">{fmtTime(a.created_at)}</span>
            </div>
            <div className="small">{a.sms_preview}{a.sms_preview.length >= 80 ? "…" : ""}</div>
          </div>
        );
      })}
      <CaseModal result={open} onClose={() => setOpen(null)} />
    </div>
  );
}
