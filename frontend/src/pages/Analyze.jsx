import { useState, useEffect } from "react";
import { analyzeSms, analyzeTxn, getSamples, getHistory, precheck } from "../services/api";
import RiskCard from "../components/RiskCard";
import { BAND_COLORS, bandOf } from "../constants";
import { useAuth } from "../auth";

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
  const { user, can } = useAuth();
  const staff = can("analyst");          // analysts may check as any dataset user and replay transactions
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
    if (staff) getSamples().then(setSamples).catch(() => {});
  }, [staff]);

  async function run(fn) {
    setError("");
    setLoading(true);
    try {
      setResult(await fn());
      refreshHistory();
    } catch (e) {
      setError(e.message.startsWith("The feature store") || e.status ? e.message
        : "Could not reach the backend, or the model is not loaded. Is uvicorn running on port 8000?");
    } finally {
      setLoading(false);
    }
  }

  const setField = (k) => (e) => setPay({ ...pay, [k]: e.target.value });
  const handlePrecheck = () => {
    if ((staff && !pay.user_id.trim()) || !pay.payee_vpa.includes("@") || !(Number(pay.amount) > 0)) {
      setError(staff ? "Enter a user id, a payee UPI id (with @) and an amount." : "Enter a payee UPI id (with @) and an amount.");
      return;
    }
    if (!staff && !user.upi_user_id) {
      setError("Set your UPI user id under My account first (demo users U0001-U1000).");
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
      <div className="hero">
        <h1>Check a UPI payment</h1>
        <p>Paste a transaction SMS, replay a real transaction with full user and graph context, or check a payment
          before paying. Every result explains why, names the fraud type and says what to do.</p>
        <div className="pills"><span>XGBoost + GraphSAGE</span><span>SHAP reasons</span><span>Fraud types C1-C9</span><span>English / हिंदी</span></div>
      </div>

      <div className="card step">
      <div className="step-head"><span className="step-num">1</span><h3>Paste any SMS <span className="muted small">text-only model</span></h3></div>
      <textarea rows={4} value={sms} onChange={(e) => setSms(e.target.value)} placeholder="Paste SMS text here..." />
      <div className="row">
        <button onClick={handleSubmit} disabled={loading}>{loading ? "Analyzing..." : "Analyze SMS"}</button>
        {EXAMPLES.map((ex, i) => (
          <button key={i} className="ghost" onClick={() => setSms(ex)}>Example {i + 1}</button>
        ))}
      </div>
      </div>

      {staff && (
      <div className="card step">
      <div className="step-head"><span className="step-num">2</span><h3>Replay a transaction <span className="muted small">full-context model + graph</span></h3></div>
      <select defaultValue="" disabled={loading || samples.length === 0}
              onChange={(e) => e.target.value && run(() => analyzeTxn(e.target.value))}>
        <option value="">{samples.length ? "Choose a test-period transaction..." : "No samples (backend/model not ready)"}</option>
        {samples.map((s) => (
          <option key={s.txn_id} value={s.txn_id}>
            {s.txn_id} | {s.preview}
          </option>
        ))}
      </select>
      </div>
      )}

      <div className="card step">
      <div className="step-head"><span className="step-num">{staff ? 3 : 2}</span><h3>Check a payment before paying <span className="muted small">pre-payment model</span></h3></div>
      <p className="muted small">Live history and network features from the feature store + the payment details. No SMS needed.</p>
      <div className="pc-grid">
        {staff
          ? <input placeholder="User id (e.g. U0042)" value={pay.user_id} onChange={setField("user_id")} />
          : <input disabled value={`Paying as ${user.upi_user_id || "(set UPI user id)"}`} />}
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
      </div>

      {error && <p className="error">{error}</p>}
      {result && <RiskCard result={result} onSaved={refreshHistory} />}

      <h3>{staff ? "Recent checks" : "Your recent checks"}</h3>
      {history.length === 0 && <p className="muted small">Nothing yet.</p>}
      {history.map((h) => (
        <div key={h.id} className="hist" style={{ "--hist-color": BAND_COLORS[bandOf(h)] }} onClick={() => setResult(h)}>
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
