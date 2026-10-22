import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { getEntityRisk, getGraph, getHistory } from "../services/api";
import GraphView from "../components/GraphView";
import { CATEGORIES, payeeOf } from "../constants";

function Reputation({ vpa, e }) {
  if (!e) return null;
  const bad = e.reports > 0 || e.confirmed_fraud > 0;
  return (
    <div className={`card side ${bad ? "bad" : ""}`}>
      <h3>{vpa}</h3>
      <p className={bad ? "error" : "muted small"}>
        {bad ? "Reported or confirmed as fraud by users." : e.known ? "No complaints so far." : "Never seen in stored checks."}
      </p>
      <table className="kv">
        <tbody>
          <tr><td>Reputation</td><td><b>{(e.reputation ?? 1).toFixed(2)}</b> / 1</td></tr>
          <tr><td>Reports</td><td><b>{e.reports ?? 0}</b></td></tr>
          <tr><td>Confirmed fraud</td><td><b>{e.confirmed_fraud ?? 0}</b></td></tr>
          <tr><td>Distinct payers (stored checks)</td><td>{e.fan_in ?? 0}</td></tr>
          <tr><td>Checks</td><td>{e.checks ?? 0}</td></tr>
        </tbody>
      </table>
      {e.category_counts && Object.keys(e.category_counts).length > 0 && (
        <p className="small">Confirmed types: {Object.entries(e.category_counts).map(([c, n]) =>
          <span key={c} className="chip" title={CATEGORIES[c]}>{c} × {n}</span>)}</p>
      )}
      <p className="small muted">reputation = 1 − 0.15 × reports − 0.35 × confirmed fraud</p>
    </div>
  );
}

export default function Graph() {
  const [params, setParams] = useSearchParams();
  const vpa = params.get("vpa") || "";
  const [input, setInput] = useState(vpa);
  const [graph, setGraph] = useState(null);
  const [entity, setEntity] = useState(null);
  const [msg, setMsg] = useState("");
  const [loading, setLoading] = useState(false);
  const [recent, setRecent] = useState([]);

  useEffect(() => {
    getHistory({ limit: 50 }).then((rows) => setRecent([...new Set(rows.map(payeeOf).filter(Boolean))].slice(0, 10)))
      .catch(() => {});
  }, []);

  useEffect(() => {
    setInput(vpa);
    if (!vpa) { setGraph(null); setEntity(null); setMsg(""); return; }
    let alive = true;
    setLoading(true); setMsg("");
    Promise.allSettled([getGraph(vpa), getEntityRisk(vpa)]).then(([g, e]) => {
      if (!alive) return;
      setGraph(g.status === "fulfilled" ? g.value : null);
      setEntity(e.status === "fulfilled" ? e.value : null);
      if (g.status === "rejected" || !g.value) {
        setMsg(e.status === "rejected"
          ? "Backend not reachable."
          : "No payments to this UPI id in the transaction data, so there is no graph. Its reputation from stored checks is shown.");
      }
      setLoading(false);
    });
    return () => { alive = false; };
  }, [vpa]);

  const go = (v) => { const t = v.trim(); if (t) setParams({ vpa: t }); };
  const suspicious = (graph?.nodes || []).filter((n) => n.suspicious);

  return (
    <div className="page wide">
      <h1>Graph view</h1>
      <p className="muted">Enter a payee UPI id to see who paid it, which devices were involved, and what users reported.</p>
      <form className="filters" onSubmit={(e) => { e.preventDefault(); go(input); }}>
        <input className="grow" value={input} onChange={(e) => setInput(e.target.value)} placeholder="payee@upi" />
        <button type="submit" disabled={loading}>{loading ? "Loading…" : "Show graph"}</button>
      </form>
      {recent.length > 0 && (
        <p className="small">Recent payees: {recent.map((r) =>
          <button key={r} type="button" className="chip link" onClick={() => go(r)}>{r}</button>)}</p>
      )}
      {msg && <p className="muted">{msg}</p>}

      {vpa && (graph || entity) && (
        <div className="split">
          <div className="card grow">
            {graph ? <GraphView graph={graph} /> : <p className="muted">No graph for this payee.</p>}
            {graph && graph.txn_id && <p className="small muted">Built around the latest payment to this payee ({graph.txn_id}).</p>}
          </div>
          <div>
            <Reputation vpa={vpa} e={entity} />
            {suspicious.length > 0 && (
              <div className="card side bad">
                <b>Suspicious accounts in this graph</b>
                <ul className="small">{suspicious.map((n) =>
                  <li key={n.id}><button type="button" className="chip link" onClick={() => go(n.id)}>{n.id}</button></li>)}</ul>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
