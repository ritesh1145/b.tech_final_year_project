import GraphView from "./GraphView";
const COLORS = { Low: "#2e9e5b", Medium: "#e0a100", High: "#d63a2f" };
const MODE = {
  text_only: "Text-only model (SMS content, 10 features)",
  full_context: "Full-context model (SMS + user history + graph, 36 features)",
};

export default function RiskCard({ result }) {
  const color = COLORS[result.risk_band] || "#555";
  const p = result.parsed;
  const maxImpact = Math.max(...result.top_factors.map((f) => Math.abs(f.impact)), 0.001);
  const gt = result.ground_truth;

  return (
    <div className="card">
      <div className="score" style={{ color }}>
        {(result.risk_score * 100).toFixed(0)}%
        <span className="band" style={{ background: color }}>{result.risk_band} risk</span>
      </div>
      <p className="small muted">{MODE[result.mode] || result.mode}</p>

      {gt && (
        <p className="truth">
          Demo ground truth: <b>{gt.is_fraud ? "FRAUD" : "legitimate"}</b> ({gt.scenario})
        </p>
      )}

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
