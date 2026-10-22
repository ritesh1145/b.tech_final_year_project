import { useCallback, useEffect, useState } from "react";
import { getHistory, labelCase } from "../services/api";
import { BAND_COLORS, CATEGORIES, bandOf, fmtTime, payeeOf } from "../constants";

function Case({ c, onDone }) {
  const predicted = c.category && c.category.primary;
  const [cat, setCat] = useState(predicted || "");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const band = bandOf(c);
  const reasons = [...(c.top_factors || [])].sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact)).slice(0, 3);
  const payee = payeeOf(c);

  const label = async (lbl) => {
    setBusy(true); setErr("");
    try { await labelCase(c.id, lbl, lbl === "fraud" ? cat : null); onDone(c.id); }
    catch { setErr("Could not save the label. Is the backend running?"); setBusy(false); }
  };

  return (
    <div className="card case" style={{ borderLeft: `5px solid ${BAND_COLORS[band] || "#999"}` }}>
      <div className="alert-top">
        <span className="band" style={{ background: BAND_COLORS[band] || "#999" }}>{band}</span>
        <b>{(c.risk_score * 100).toFixed(0)}%</b>
        {predicted
          ? <span>predicted <span className="ctype">{predicted}</span> {c.category.primary_name || CATEGORIES[predicted]}</span>
          : <span className="muted small">no fraud type predicted</span>}
        <span className="muted small grow">{payee ? `payee ${payee}` : ""}</span>
        <span className="muted small">{fmtTime(c.created_at)}</span>
      </div>
      <p className={`sms ${c.sms_deleted ? "muted" : ""}`}>{c.sms_text}</p>
      <b className="small">Top reasons (SHAP)</b>
      <ul className="small reasons">
        {reasons.map((f) => (
          <li key={f.feature}>
            <span style={{ color: f.impact > 0 ? "#d63a2f" : "#2e9e5b" }}>{f.impact > 0 ? "▲" : "▼"} {f.impact.toFixed(2)}</span>{" "}
            {f.description}
          </li>
        ))}
        {reasons.length === 0 && <li className="muted">No explanation stored.</li>}
      </ul>
      <div className="row">
        <select className="inline" value={cat} onChange={(e) => setCat(e.target.value)} disabled={busy}>
          <option value="">Fraud type unknown</option>
          {Object.entries(CATEGORIES).map(([k, n]) => <option key={k} value={k}>{k} {n}</option>)}
        </select>
        <button className="btn-fraud" disabled={busy} onClick={() => label("fraud")}>Fraud</button>
        <button className="ghost" disabled={busy} onClick={() => label("not_fraud")}>Not fraud</button>
      </div>
      {err && <p className="error small">{err}</p>}
    </div>
  );
}

export default function Review() {
  const [withHigh, setWithHigh] = useState(false);
  const [cases, setCases] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [done, setDone] = useState(0);

  const load = useCallback(() => {
    setLoading(true);
    getHistory({ limit: 200, level: withHigh ? "Medium,High" : "Medium", unlabelled: true })
      .then((r) => { setCases(r); setError(""); })
      .catch(() => setError("Could not load the queue. Is the backend running on port 8000?"))
      .finally(() => setLoading(false));
  }, [withHigh]);
  useEffect(() => { load(); }, [load]);

  const remove = (id) => { setCases((cs) => cs.filter((c) => c.id !== id)); setDone((n) => n + 1); };

  return (
    <div className="page">
      <div className="page-head">
        <h1>Review queue</h1>
        <span className="count">{loading ? "…" : cases.length} left</span>
      </div>
      <p className="muted">
        Unlabelled uncertain checks. Your label is saved as an analyst-confirmed feedback; marking fraud also lowers the
        payee's reputation.
      </p>
      <div className="row">
        <label className="small"><input type="checkbox" checked={withHigh} onChange={(e) => setWithHigh(e.target.checked)} /> Include High risk</label>
        <button className="ghost" onClick={load}>Refresh</button>
        {done > 0 && <span className="muted small">{done} labelled this session</span>}
      </div>
      {error && <p className="error">{error}</p>}
      {!loading && !error && cases.length === 0 && (
        <p className="muted empty">Queue is empty. Nothing {withHigh ? "Medium or High" : "Medium"} is waiting for a label.</p>
      )}
      {cases.map((c) => <Case key={c.id} c={c} onDone={remove} />)}
    </div>
  );
}
