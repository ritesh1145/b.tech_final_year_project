import { useState } from "react";
import GraphView from "./GraphView";
import { sendFeedback, reportVpa, recordAction } from "../services/api";
const COLORS = { Low: "#2e9e5b", Medium: "#e0a100", High: "#d63a2f", Critical: "#8e1b14" };
const SOURCE = { rule: "matched a rule", model: "category classifier", shap: "SHAP fallback" };

function Advice({ result }) {
  const [lang, setLang] = useState("en");
  const { category: c, advice: a, stage } = result;
  if (!c || !c.primary || !a) return null;
  return (
    <div className={`advice ${stage === "post_payment" ? "post" : ""}`}>
      <div className="advice-head">
        <div>
          <span className="ctype">{c.primary}</span> <b>{c.primary_name}</b>
          {c.secondary && <span className="muted small"> &nbsp;also possible: {c.secondary} {c.secondary_name}</span>}
        </div>
        <div className="lang">
          <button className={lang === "en" ? "" : "ghost"} onClick={() => setLang("en")}>EN</button>
          <button className={lang === "hi" ? "" : "ghost"} onClick={() => setLang("hi")}>हिंदी</button>
        </div>
      </div>
      <p className="small muted">
        {c.reason} ({SOURCE[c.source] || c.source}, confidence {(c.confidence * 100).toFixed(0)}%)
      </p>
      <h4>{stage === "post_payment" ? "Money already sent? Do this now" : "Before you pay"}</h4>
      <ol>{a[lang].map((t) => <li key={t}>{t}</li>)}</ol>
      <div className="row">
        {a.actions.map((x) => <span key={x.id} className="chip">{x.label}</span>)}
      </div>
      <p className="small muted">Advice: {a.playbook_version}</p>
    </div>
  );
}
const MODE = {
  text_only: "Text-only model (SMS content, 10 features)",
  full_context: "Full-context model (SMS + user history + graph, 36 features)",
  precheck: "Precheck model (payment details + live history and graph features, before any SMS)",
};

function Feedback({ result, onSaved }) {
  const [msg, setMsg] = useState(result.feedback_label ? `Feedback already saved: ${result.feedback_label}` : "");
  const [busy, setBusy] = useState(false);
  const vpa = result.parsed && result.parsed.vpa;
  const cat = result.category && result.category.primary;
  const flagged = result.risk_band !== "Low";
  const go = async (fn, done) => {
    setBusy(true);
    try { await fn(); setMsg(done); onSaved && onSaved(); }
    catch { setMsg("Could not save. Is the backend running?"); }
    finally { setBusy(false); }
  };
  return (
    <div className="feedback">
      <b>Was this right?</b>
      <div className="row">
        <button className="ghost" disabled={busy}
                onClick={() => go(() => sendFeedback(result.id, "fraud", cat), "Saved: marked as fraud. The payee's reputation is lowered for everyone.")}>
          Yes, this was fraud
        </button>
        <button className="ghost" disabled={busy}
                onClick={() => go(() => sendFeedback(result.id, "not_fraud"), "Saved: marked as not fraud.")}>
          No, it was safe
        </button>
        {flagged && (
          <>
            <button className="ghost" disabled={busy}
                    onClick={() => go(() => recordAction(result.id, "cancelled"), "Saved: you cancelled the payment.")}>I cancelled</button>
            <button className="ghost" disabled={busy}
                    onClick={() => go(() => recordAction(result.id, "paid_anyway"), "Saved: you paid anyway.")}>I paid anyway</button>
          </>
        )}
        {vpa && (
          <button className="ghost danger" disabled={busy}
                  onClick={() => go(() => reportVpa(vpa, cat ? `suspected ${cat}` : null), `Reported ${vpa}.`)}>
            Report {vpa}
          </button>
        )}
      </div>
      {msg && <p className="small muted">{msg}</p>}
      <p className="small muted">Check id: {result.id}</p>
    </div>
  );
}

export default function RiskCard({ result, onSaved }) {
  const color = COLORS[result.risk_band] || "#555";
  const critical = result.severity === "Critical";
  const rep = result.payee_reputation;
  const p = result.parsed;
  const maxImpact = Math.max(...result.top_factors.map((f) => Math.abs(f.impact)), 0.001);
  const gt = result.ground_truth;

  return (
    <div className="card risk-card" style={{ "--risk": color, "--pct": Math.round(result.risk_score * 100) }}>
      <div className="risk-top">
        <div className="meter"><b>{(result.risk_score * 100).toFixed(0)}%</b></div>
        <div>
          <div className="score" style={{ color }}>
            {result.risk_band} risk
            {critical && <span className="band" style={{ background: COLORS.Critical }}>Critical: money already sent</span>}
          </div>
          <p className="small muted" style={{ margin: "4px 0 0" }}>{MODE[result.mode] || result.mode}</p>
        </div>
      </div>

      {gt && (
        <p className="truth">
          Demo ground truth: <b>{gt.is_fraud ? "FRAUD" : "legitimate"}</b> ({gt.scenario})
        </p>
      )}

      {rep && (rep.reports > 0 || rep.confirmed_fraud > 0) && (
        <p className="note warn">
          This payee was reported {rep.reports} time(s) and confirmed as fraud {rep.confirmed_fraud} time(s) by other
          users (reputation {rep.reputation.toFixed(2)} of 1).
        </p>
      )}

      <Advice key={result.id} result={result} />

      <h3>Why this score <span className="muted small">({result.explanation_method})</span></h3>
      <p className="small muted">
        <span className="dot" style={{ background: "#d63a2f" }} /> pushes risk up &nbsp;
        <span className="dot" style={{ background: "#2e9e5b" }} /> pushes risk down
      </p>
      {result.top_factors.map((f) => (
        <div key={f.feature} className="factor">
          <div className="factor-label">
            <span>{f.description}</span>
            <b>{f.impact > 0 ? "+" : ""}{f.impact.toFixed(2)}</b>
          </div>
          <div className="bar-bg">
            <div className="bar" style={{
              width: `${(Math.abs(f.impact) / maxImpact) * 100}%`,
              background: f.impact > 0 ? "#d63a2f" : "#2e9e5b" }} />
          </div>
        </div>
      ))}
      <p className="small muted">
        Values are SHAP contributions in log-odds; they add up (with a base of {result.base_value}) to the model's output.
      </p>

      <Feedback key={`fb-${result.id}`} result={result} onSaved={onSaved} />

      {result.graph_evidence && <GraphView graph={result.graph_evidence} />}

      <h3>Extracted details</h3>
      <p className="small">
        Amount: {p.amount ?? "-"} | Payee: {p.vpa ?? "-"} | Type: {p.txn_type} |
        Link/phone: {p.contains_url_or_phone ? "yes" : "no"} | Urgency: {p.urgency_score}/5
      </p>
      <p className="small muted">
        Graph evidence: {result.graph_evidence ? "shown above" : "only for replayed transactions (needs a known user)"} | model: {result.model_version}
      </p>
    </div>
  );
}
