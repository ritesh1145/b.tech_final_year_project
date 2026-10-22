import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { getHistory } from "../services/api";
import CaseModal from "../components/CaseModal";
import { BAND_COLORS, CATEGORIES, LEVELS, MODES, bandOf, fmtTime, payeeOf } from "../constants";

const EMPTY = { level: "", category: "", date_from: "", date_to: "", mode: "", unlabelled: false };
// Local calendar day -> UTC timestamp of its start (or of the next day's start for "to"), as the DB stores UTC.
const utcBound = (day, plusDays) => {
  if (!day) return "";
  const [y, m, d] = day.split("-").map(Number);
  return new Date(y, m - 1, d + plusDays).toISOString().slice(0, 19);
};
const ACTION = { cancelled: "cancelled", paid_anyway: "paid anyway", ignored: "ignored", reported: "reported" };

export default function History() {
  const [f, setF] = useState(EMPTY);
  const [rows, setRows] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [open, setOpen] = useState(null);

  const load = useCallback(() => {
    setLoading(true);
    getHistory({ limit: 200, ...f, date_from: utcBound(f.date_from, 0), date_to: utcBound(f.date_to, 1) })
      .then((r) => { setRows(r); setError(""); })
      .catch(() => setError("Could not load history. Is the backend running on port 8000?"))
      .finally(() => setLoading(false));
  }, [f]);
  useEffect(() => { load(); }, [load]);

  const set = (k) => (e) => setF({ ...f, [k]: e.target.type === "checkbox" ? e.target.checked : e.target.value });

  return (
    <div className="page wide">
      <h1>History</h1>
      <p className="muted">Every stored check, newest first. Click a row for the full risk card.</p>

      <div className="filters">
        <select value={f.level} onChange={set("level")}>
          <option value="">All risk levels</option>
          {LEVELS.map((l) => <option key={l} value={l}>{l}</option>)}
        </select>
        <select value={f.category} onChange={set("category")}>
          <option value="">All fraud types</option>
          {Object.entries(CATEGORIES).map(([c, n]) => <option key={c} value={c}>{c} {n}</option>)}
        </select>
        <label>From <input type="date" value={f.date_from} onChange={set("date_from")} /></label>
        <label>To <input type="date" value={f.date_to} onChange={set("date_to")} /></label>
        <select value={f.mode} onChange={set("mode")}>
          <option value="">All modes</option>
          {Object.entries(MODES).map(([m, n]) => <option key={m} value={m}>{n}</option>)}
        </select>
        <label><input type="checkbox" checked={f.unlabelled} onChange={set("unlabelled")} /> Unlabelled only</label>
        <button className="ghost" onClick={() => setF(EMPTY)}>Clear</button>
      </div>
      <p className="muted small">
        {loading ? "Loading…" : `${rows.length} check(s)`}
      </p>
      {error && <p className="error">{error}</p>}

      <div className="table-wrap">
        <table className="table clickable">
          <thead>
            <tr>
              <th>Time</th><th>SMS</th><th>Risk</th><th>Score</th><th>Fraud type</th>
              <th>Mode</th><th>Payee</th><th>User action</th><th>Feedback</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((h) => {
              const band = bandOf(h);
              const payee = payeeOf(h);
              return (
                <tr key={h.id} onClick={() => setOpen(h)}>
                  <td className="nowrap">{fmtTime(h.created_at)}</td>
                  <td className={`sms-cell ${h.sms_deleted ? "muted" : ""}`} title={h.sms_text}>
                    {h.sms_deleted ? <i>SMS deleted after 7 days</i> : h.sms_text.slice(0, 70) + (h.sms_text.length > 70 ? "…" : "")}
                  </td>
                  <td><span className="band" style={{ background: BAND_COLORS[band] || "#999" }}>{band}</span></td>
                  <td>{(h.risk_score * 100).toFixed(0)}%</td>
                  <td>{h.category && h.category.primary
                    ? <span title={CATEGORIES[h.category.primary]}><span className="ctype">{h.category.primary}</span></span>
                    : <span className="muted">-</span>}</td>
                  <td className="nowrap">{MODES[h.mode] || h.mode}</td>
                  <td onClick={(e) => e.stopPropagation()}>
                    {payee ? <Link to={`/graph?vpa=${encodeURIComponent(payee)}`}>{payee}</Link> : <span className="muted">-</span>}
                  </td>
                  <td>{ACTION[h.user_action] || <span className="muted">-</span>}</td>
                  <td>{h.feedback_label
                    ? <span className={`tag ${h.feedback_label === "fraud" ? "tag-fraud" : "tag-safe"}`}>
                        {h.feedback_label === "fraud" ? "fraud" : "not fraud"}
                      </span>
                    : <span className="muted">unlabelled</span>}</td>
                </tr>
              );
            })}
            {!loading && rows.length === 0 && (
              <tr><td colSpan={9} className="muted empty">No checks match these filters.</td></tr>
            )}
          </tbody>
        </table>
      </div>
      <CaseModal result={open} onClose={() => setOpen(null)} onSaved={load} />
    </div>
  );
}
