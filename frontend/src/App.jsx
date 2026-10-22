import { useState, useEffect } from "react";
import { analyzeSms, analyzeTxn, getSamples, getHistory } from "./services/api";
import RiskCard from "./components/RiskCard";
import "./App.css";

const EXAMPLES = [
  "Rs.450.00 debited from A/c XX1234 to VPA swiggy@icici on 02-04-26. UPI Ref No 123456789012. -HDFC",
  "Dear customer, your KYC has expired. Account will be blocked immediately. Update now: http://bit.ly/abcXyz or call 9876543210",
  "Payment request Rs.25000 from refunddesk12@upi. Approve and enter UPI PIN to receive your refund.",
];

export default function App() {
  const [sms, setSms] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [samples, setSamples] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const refreshHistory = () => getHistory().then(setHistory).catch(() => {});
  useEffect(() => {
    refreshHistory();
    getSamples().then(setSamples).catch(() => {});
  }, []);

  async function run(fn) {
    setError("");
    setLoading(true);
    try {
      setResult(await fn());
      refreshHistory();
    } catch (e) {
      setError("Could not reach the backend, or the model is not loaded. Is uvicorn running on port 8000?");
    } finally {
      setLoading(false);
    }
  }

  const handleSubmit = () => {
    if (!sms.trim()) { setError("Paste an SMS first."); return; }
    run(() => analyzeSms(sms));
  };

  return (
    <div className="page">
      <h1>UPI Fraud Detector</h1>
      <p className="muted">Paste a transaction SMS, or replay a real transaction with full user and graph context.</p>

      <h3>1. Paste any SMS (text-only model)</h3>
      <textarea rows={4} value={sms} onChange={(e) => setSms(e.target.value)} placeholder="Paste SMS text here..." />
      <div className="row">
        <button onClick={handleSubmit} disabled={loading}>{loading ? "Analyzing..." : "Analyze SMS"}</button>
        {EXAMPLES.map((ex, i) => (
          <button key={i} className="ghost" onClick={() => setSms(ex)}>Example {i + 1}</button>
        ))}
      </div>

      <h3>2. Replay a transaction (full-context model)</h3>
      <select defaultValue="" disabled={loading || samples.length === 0}
              onChange={(e) => e.target.value && run(() => analyzeTxn(e.target.value))}>
        <option value="">{samples.length ? "Choose a test-period transaction..." : "No samples (backend/model not ready)"}</option>
        {samples.map((s) => (
          <option key={s.txn_id} value={s.txn_id}>
            {s.txn_id} | {s.preview}
          </option>
        ))}
      </select>

      {error && <p className="error">{error}</p>}
      {result && <RiskCard result={result} onSaved={refreshHistory} />}

      <h3>Recent checks</h3>
      {history.length === 0 && <p className="muted small">Nothing yet.</p>}
      {history.map((h) => (
        <div key={h.id} className="hist" onClick={() => setResult(h)}>
          <span>#{h.id} {h.sms_text.slice(0, 60)}...</span>
          <b>
            {h.feedback_label && <span className="tag">{h.feedback_label === "fraud" ? "confirmed fraud" : "marked safe"}</span>}
            {h.risk_band} ({(h.risk_score * 100).toFixed(0)}%)
          </b>
        </div>
      ))}
    </div>
  );
}
