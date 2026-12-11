// Dependency-free SVG view of the graph around one transaction.
// Red edge = pushed the GraphSAGE score UP, green = pulled it DOWN (thickness = size), grey = no importance computed.
// Red node = a payee that users reported or confirmed as fraud (node.suspicious, from /api/graph/{vpa}).
import { useEffect, useState } from "react";
import { getGraphImportance } from "../services/api";

const COLOR = { user: "#5dade2", vpa: "#f0a030", device: "#58d68d", suspicious: "#d63a2f" };

function layout(g) {
  const cur = g.edges.find((e) => e.label === "this payment");
  const dev = g.edges.find((e) => e.label === "used device");
  const userId = (cur || dev).source;
  const payee = cur ? cur.target : null;
  const pos = {};
  pos[userId] = [140, 190];
  if (payee) pos[payee] = [440, 190];
  if (dev) pos[dev.target] = [140, 330];
  const spread = (ids, x, y0, y1) =>
    ids.forEach((id, i) => { pos[id] = [x, ids.length === 1 ? (y0 + y1) / 2 : y0 + (i * (y1 - y0)) / (ids.length - 1)]; });
  spread([...new Set(g.edges.filter((e) => e.label === "earlier payment").map((e) => e.source))], 720, 40, 340);
  spread([...new Set(g.edges.filter((e) => e.label === "also used device").map((e) => e.source))], 380, 330, 330 + 0);
  g.edges.filter((e) => e.label === "also used device").forEach((e, i, a) => { pos[e.source] = [300 + (i * 330) / Math.max(a.length - 1, 1), 400]; });
  const usual = [...new Set(g.edges.filter((e) => e.label === "usual payee").map((e) => e.target))];
  usual.forEach((id, i) => { pos[id] = [60 + (i * 440) / Math.max(usual.length - 1, 1), 50]; });
  return pos;
}

export default function GraphView({ graph: evidence }) {
  // Edge importance is not part of the check (it is slow); fetch it only when the user asks for it.
  const [imp, setImp] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => { setImp(null); setError(""); }, [evidence?.txn_id]);
  if (!evidence || !evidence.edges?.length) return null;
  const graph = imp ? { ...evidence, edges: imp.edges, graphsage_prob: imp.graphsage_prob,
                        importance_available: imp.importance_available } : evidence;
  const loadImportance = () => {
    setLoading(true); setError("");
    getGraphImportance(evidence.txn_id)
      .then((r) => (r.importance_available ? setImp(r) : setError(r.importance_error || "not available")))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };
  const pos = layout(graph);
  const type = Object.fromEntries(graph.nodes.map((n) => [n.id, n.suspicious ? "suspicious" : n.type]));
  const anySuspicious = graph.nodes.some((n) => n.suspicious);
  const maxImp = Math.max(...graph.edges.map((e) => Math.abs(e.importance || 0)), 0.001);
  const short = (s) => (s.length > 16 ? s.slice(0, 15) + "…" : s);

  return (
    <div>
      <h3>Graph evidence <span className="muted small">(only events before this transaction)</span></h3>
      <ul className="small">{graph.explanation.map((t, i) => <li key={i}>{t}</li>)}</ul>
      <svg viewBox="0 0 820 440" className="graph">
        {graph.edges.map((e, i) => {
          const a = pos[e.source], b = pos[e.target];
          if (!a || !b) return null;
          const imp = e.importance;
          const color = e.current ? "#1b2430" : imp == null ? "#9aa5b1" : imp > 0 ? "#d63a2f" : "#2e9e5b";
          const w = e.current ? 3 : imp != null ? 1 + (Math.abs(imp) / maxImp) * 5 : 1.5;
          return (
            <g key={i}>
              <line x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke={color} strokeWidth={w}
                    strokeDasharray={e.current ? "" : "5 3"} opacity={e.current ? 1 : 0.75} />
              {imp != null && Math.abs(imp) >= 0.01 && (
                <text x={(a[0] + b[0]) / 2} y={(a[1] + b[1]) / 2 - 4} fontSize="11" fill={color} textAnchor="middle">
                  {imp > 0 ? "+" : ""}{imp.toFixed(2)}
                </text>
              )}
            </g>
          );
        })}
        {Object.entries(pos).map(([id, [x, y]]) => (
          <g key={id}>
            <circle cx={x} cy={y} r={16} fill={COLOR[type[id]] || "#ccc"}
                    stroke={type[id] === "suspicious" ? "#8e1b14" : "#fff"} strokeWidth={type[id] === "suspicious" ? 4 : 2} />
            <text x={x} y={y + 30} fontSize="10.5" textAnchor="middle" fill="currentColor">{short(id)}</text>
          </g>
        ))}
      </svg>
      <p className="small muted">
        <span className="dot" style={{ background: COLOR.user }} /> user &nbsp;
        <span className="dot" style={{ background: COLOR.vpa }} /> payee &nbsp;
        {anySuspicious && <><span className="dot" style={{ background: COLOR.suspicious }} /> reported / confirmed-fraud payee &nbsp;</>}
        <span className="dot" style={{ background: COLOR.device }} /> device &nbsp;|&nbsp; solid = this transaction,
        dashed = earlier activity.
        {graph.importance_available
          ? ` Edge numbers show how much each link changed GraphSAGE's fraud probability (GraphSAGE says ${(graph.graphsage_prob * 100).toFixed(0)}%). When that probability is already near 0 or 100%, removing one link changes little, so the numbers can be near zero.`
          : evidence.importance_on_request
            ? <> <button className="small" onClick={loadImportance} disabled={loading}>
                {loading ? "Computing edge importance…" : "Show edge importance"}</button>{error && ` (${error})`}</>
            : " Edge importance needs torch + torch_geometric (optional)."}
      </p>
    </div>
  );
}
