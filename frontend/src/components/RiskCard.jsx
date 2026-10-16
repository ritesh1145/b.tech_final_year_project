import { useState } from "react";
import GraphView from "./GraphView";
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
};

export default function RiskCard({ result }) {
  const color = COLORS[result.risk_band] || "#555";
  const critical = result.severity === "Critical";
  const p = result.parsed;
  const maxImpact = Math.max(...result.top_factors.map((f) => Math.abs(f.impact)), 0.001);
  const gt = result.ground_truth;

  return (
    <div className="card">
      <div className="score" style={{ color }}>
        {(result.risk_score * 100).toFixed(0)}%
        <span className="band" style={{ background: color }}>{result.risk_band} risk</span>
        {critical && <span className="band" style={{ background: COLORS.Critical }}>Critical: money already sent</span>}
      </div>
      <p className="small muted">{MODE[result.mode] || result.mode}</p>

      {gt && (
        <p className="truth">
          Demo ground truth: <b>{gt.is_fraud ? "FRAUD" : "legitimate"}</b> ({gt.scenario})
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
