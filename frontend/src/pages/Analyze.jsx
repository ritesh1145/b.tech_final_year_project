import { useState, useEffect } from "react";
import { analyzeSms, analyzeTxn, getSamples, getHistory, precheck } from "../services/api";
import RiskCard from "../components/RiskCard";

const EXAMPLES = [
  "Rs.450.00 debited from A/c XX1234 to VPA swiggy@icici on 02-04-26. UPI Ref No 123456789012. -HDFC",
  "Dear customer, your KYC has expired. Account will be blocked immediately. Update now: http://bit.ly/abcXyz or call 9876543210",
  "Payment request Rs.25000 from refunddesk12@upi. Approve and enter UPI PIN to receive your refund.",
];

// Ready-made payments for the precheck demo (users / devices / payees exist in the dataset history)
const PAYMENTS = [
  { label: "Usual shop payment", user_id: "U0042", payee_vpa: "swiggy@icici", amount: 350, channel: "qr",
    app: "GPay", device_id: "D0042", text: "" },
  { label: "Refund collect request", user_id: "U0042", payee_vpa: "refunddesk12@upi", amount: 25000,
    channel: "collect", app: "GPay", device_id: "D0042", text: "Approve to receive your refund" },
  { label: "Large payment to a stranger", user_id: "U0120", payee_vpa: "rahul.9131@ybl", amount: 48000,
    channel: "link", app: "PhonePe", device_id: "D0120", text: "" },
];
const EMPTY_PAYMENT = { user_id: "", payee_vpa: "", amount: "", channel: "qr", app: "GPay", device_id: "", text: "" };

export default function Analyze() {
  const [pay, setPay] = useState(EMPTY_PAYMENT);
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
      setError(e.message.startsWith("The feature store") ? e.message
        : "Could not reach the backend, or the model is not loaded. Is uvicorn running on port 8000?");
    } finally {
      setLoading(false);
    }
  }

  const setField = (k) => (e) => setPay({ ...pay, [k]: e.target.value });
  const handlePrecheck = () => {
    if (!pay.user_id.trim() || !pay.payee_vpa.includes("@") || !(Number(pay.amount) > 0)) {
      setError("Enter a user id, a payee UPI id (with @) and an amount.");
      return;
    }
    const body = { ...pay, amount: Number(pay.amount), text: pay.text || null, device_id: pay.device_id || null };
    delete body.label;
    run(() => precheck(body).catch((e) => {
      if (e.message === "loading") throw new Error("The feature store is still loading the history - try again in a few seconds.");
      throw e;
    }));
  };

  const handleSubmit = () => {
    if (!sms.trim()) { setError("Paste an SMS first."); return; }
    run(() => analyzeSms(sms));
  };

  return (
    <div className="page">
      <h1>UPI Fraud Detector</h1>
      <p className="muted">Paste a transaction SMS, replay a real transaction with full user and graph context, or check a payment before paying.</p>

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

      <h3>3. Check a payment before paying (precheck)</h3>
      <p className="muted small">Live history and network features from the feature store + the payment details. No SMS needed.</p>
      <div className="pc-grid">
        <input placeholder="User id (e.g. U0042)" value={pay.user_id} onChange={setField("user_id")} />
        <input placeholder="Payee UPI id" value={pay.payee_vpa} onChange={setField("payee_vpa")} />
        <input placeholder="Amount (Rs)" type="number" min="1" value={pay.amount} onChange={setField("amount")} />
        <select value={pay.channel} onChange={setField("channel")}>
          <option value="qr">QR code</option><option value="link">Payment link</option>
          <option value="collect">Collect request</option><option value="manual">Typed UPI id</option>
        </select>
        <select value={pay.app} onChange={setField("app")}>
          {["GPay", "PhonePe", "Paytm", "BHIM", "AmazonPay", "Cred"].map((a) => <option key={a}>{a}</option>)}
        </select>
        <input placeholder="Device id (optional)" value={pay.device_id} onChange={setField("device_id")} />
        <input className="wide" placeholder="Message shown with it (optional)" value={pay.text} onChange={setField("text")} />
      </div>
      <div className="row">
        <button onClick={handlePrecheck} disabled={loading}>{loading ? "Checking..." : "Check payment"}</button>
        {PAYMENTS.map((p) => (
          <button key={p.label} className="ghost" onClick={() => setPay({ ...EMPTY_PAYMENT, ...p })}>{p.label}</button>
        ))}
      </div>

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
