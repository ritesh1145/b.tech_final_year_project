import { useEffect, useMemo, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { getModels, getTrends } from "../services/api";
import { BAND_COLORS, CATEGORIES, CATEGORY_COLORS, LEVELS } from "../constants";

const AXIS = { stroke: "#9aa5b1", fontSize: 12 };
const legendText = (v) => <span style={{ color: "#1b2430" }}>{v}</span>;   // the swatch carries the colour, text stays ink
const fmt = (v, d = 3) => (v == null ? "-" : v.toFixed(d));
const withStd = (v, s) => (v == null ? "-" : s != null ? `${fmt(v)} ± ${fmt(s)}` : fmt(v));

// One row per UTC day for the last `days` days (the API only returns days that have data).
function fillDays(rows, days) {
  const byDate = Object.fromEntries(rows.map((r) => [r.date, r]));
  const out = [];
  for (let i = days - 1; i >= 0; i--) {
    const d = new Date(Date.now() - i * 86400000).toISOString().slice(0, 10);
    const r = byDate[d] || { by_level: {}, by_category: {}, feedback: {}, total: 0 };
    out.push({ date: d.slice(5), total: r.total, ...Object.fromEntries(LEVELS.map((l) => [l, r.by_level[l] || 0])),
               ...r.by_category, fraud: r.feedback.fraud || 0, not_fraud: r.feedback.not_fraud || 0 });
  }
  return out;
}

const Empty = () => <div className="chart-empty muted">No checks yet. Analyze an SMS and come back.</div>;

export default function Trends() {
  const [days, setDays] = useState(30);
  const [trends, setTrends] = useState(null);
  const [models, setModels] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    getTrends(days).then((t) => { setTrends(t); setError(""); })
      .catch(() => { setTrends([]); setError("Could not load trends. Is the backend running on port 8000?"); });
  }, [days]);
  useEffect(() => { getModels().then(setModels).catch(() => setModels(null)); }, []);

  const data = useMemo(() => fillDays(trends || [], days), [trends, days]);
  const cats = useMemo(() => Object.keys(CATEGORIES).filter((c) => data.some((r) => r[c])), [data]);
  const empty = !trends || trends.length === 0;
  const sum = (k) => data.reduce((s, r) => s + (r[k] || 0), 0);
  const totals = { checks: sum("total"), flagged: sum("Medium") + sum("High"), fraud: sum("fraud"), not_fraud: sum("not_fraud") };
  const fbDays = data.filter((r) => r.fraud || r.not_fraud).reverse();

  return (
    <div className="page wide">
      <div className="page-head">
        <h1>Trends &amp; models</h1>
        <select className="inline" value={days} onChange={(e) => setDays(Number(e.target.value))}>
          <option value={7}>Last 7 days</option>
          <option value={30}>Last 30 days</option>
          <option value={90}>Last 90 days</option>
        </select>
      </div>
      {error && <p className="error">{error}</p>}

      <div className="tiles">
        <div className="tile"><span className="muted small">Checks</span><b>{totals.checks}</b></div>
        <div className="tile"><span className="muted small">Medium or High</span><b>{totals.flagged}</b></div>
        <div className="tile"><span className="muted small">Labelled fraud</span><b>{totals.fraud}</b></div>
        <div className="tile"><span className="muted small">Labelled not fraud</span><b>{totals.not_fraud}</b></div>
      </div>

      <div className="card">
        <h3>Checks per day by risk level</h3>
        {empty ? <Empty /> : (
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: -12 }}>
              <CartesianGrid stroke="#eef1f4" vertical={false} />
              <XAxis dataKey="date" tick={AXIS} tickLine={false} minTickGap={16} />
              <YAxis allowDecimals={false} tick={AXIS} tickLine={false} axisLine={false} />
              <Tooltip />
              <Legend itemSorter={(i) => LEVELS.indexOf(i.dataKey)} formatter={legendText} />
              {LEVELS.map((l) => (
                <Line key={l} type="linear" dataKey={l} name={`${l} risk`} stroke={BAND_COLORS[l]}
                      strokeWidth={2} dot={{ r: 3 }} activeDot={{ r: 5 }} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        )}
      </div>

      <div className="card">
        <h3>Fraud types per day <span className="muted small">(Medium or higher checks)</span></h3>
        {empty || cats.length === 0 ? <Empty /> : (
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: -12 }}>
              <CartesianGrid stroke="#eef1f4" vertical={false} />
              <XAxis dataKey="date" tick={AXIS} tickLine={false} minTickGap={16} />
              <YAxis allowDecimals={false} tick={AXIS} tickLine={false} axisLine={false} />
              <Tooltip cursor={{ fill: "#f1f4f7" }} />
              <Legend itemSorter="dataKey" formatter={legendText} />
              {cats.map((c) => (
                <Bar key={c} dataKey={c} name={`${c} ${CATEGORIES[c]}`} stackId="cat" fill={CATEGORY_COLORS[c]}
                     stroke="#fff" strokeWidth={1} maxBarSize={28} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        )}
      </div>

      <div className="card">
        <h3>Feedback labels</h3>
        {fbDays.length === 0 ? <p className="muted">No feedback yet. Label cases in the Review queue.</p> : (
          <table className="table">
            <thead><tr><th>Day</th><th>Fraud</th><th>Not fraud</th><th>Total</th></tr></thead>
            <tbody>
              {fbDays.map((r) => (
                <tr key={r.date}><td>{r.date}</td><td>{r.fraud}</td><td>{r.not_fraud}</td><td>{r.fraud + r.not_fraud}</td></tr>
              ))}
              <tr className="total"><td>All</td><td>{totals.fraud}</td><td>{totals.not_fraud}</td><td>{totals.fraud + totals.not_fraud}</td></tr>
            </tbody>
          </table>
        )}
      </div>

      <div className="card">
        <h3>Models <span className="muted small">(offline test set, time-based split; mean ± std over seeds)</span></h3>
        {!models ? <p className="muted">Could not load model metrics.</p> : (
          <>
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>Group</th><th>Model</th><th>PR-AUC</th><th>F1</th><th>Recall</th><th>Precision</th></tr></thead>
                <tbody>
                  {models.risk_models.map((m) => (
                    <tr key={m.group + m.model}>
                      <td className="muted small">{m.group}</td><td>{m.model}</td>
                      <td><b>{withStd(m.pr_auc, m.pr_auc_std)}</b></td><td>{withStd(m.f1, m.f1_std)}</td>
                      <td>{withStd(m.recall, m.recall_std)}</td><td>{withStd(m.precision, m.precision_std)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="split">
              <div className="grow">
                <h4>Fraud-type classifier (C1-C9)</h4>
                <table className="table">
                  <thead><tr><th>Setting</th><th>Method</th><th>Macro F1</th><th>Accuracy</th></tr></thead>
                  <tbody>
                    {models.categorizer.map((m) => (
                      <tr key={m.setting + m.method}><td className="muted small">{m.setting}</td><td>{m.method}</td>
                        <td>{fmt(m.macro_f1)}</td><td>{fmt(m.accuracy)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="grow">
                <h4>Stored predictions per model version</h4>
                {models.predictions_per_version.length === 0 ? <p className="muted">No checks yet.</p> : (
                  <table className="table">
                    <thead><tr><th>model_version</th><th>Predictions</th></tr></thead>
                    <tbody>
                      {models.predictions_per_version.map((m) => (
                        <tr key={m.model_version}><td>{m.model_version}</td><td>{m.predictions}</td></tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
