const COLORS = { Low: "#2e9e5b", Medium: "#e0a100", High: "#d63a2f" };

export default function RiskCard({ result }) {
  const color = COLORS[result.risk_band] || "#555";
  const p = result.parsed;
  return (
    <div className="card">
      <div className="score" style={{ color }}>
        {(result.risk_score * 100).toFixed(0)}%
        <span className="band" style={{ background: color }}>{result.risk_band} risk</span>
      </div>

      <h3>Why this score</h3>
      {result.top_factors.map((f) => (
        <div key={f.feature} className="factor">
          <div className="factor-label">
            <span>{f.description}</span>
            <b>{f.impact > 0 ? "+" : ""}{f.impact.toFixed(2)}</b>
          </div>
          <div className="bar-bg">
            <div className="bar" style={{
              width: `${Math.min(Math.abs(f.impact) * 200, 100)}%`,
              background: f.impact > 0 ? "#d63a2f" : "#2e9e5b" }} />
          </div>
        </div>
      ))}

      <h3>Extracted details</h3>
      <p className="small">
        Amount: {p.amount ?? "-"} | Payee: {p.vpa ?? "-"} | Type: {p.txn_type} |
        Link/phone: {p.contains_url_or_phone ? "yes" : "no"} | Urgency: {p.urgency_score}/5
      </p>
      <p className="small muted">
        Graph evidence: {result.graph_evidence ? "available" : "coming soon (GraphSAGE)"} |
        model: {result.model_version}
      </p>
    </div>
  );
}
