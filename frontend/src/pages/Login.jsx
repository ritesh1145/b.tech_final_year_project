import { useState } from "react";
import { useAuth } from "../auth";

export default function Login() {
  const { signIn, signUp } = useAuth();
  const [mode, setMode] = useState("signin");
  const [f, setF] = useState({ email: "", password: "", password2: "", name: "", upi_user_id: "" });
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (k) => (e) => setF({ ...f, [k]: e.target.value });
  const isNew = mode === "signup";

  const submit = async (e) => {
    e.preventDefault();
    setError("");
    if (isNew && f.password !== f.password2) { setError("The two passwords are not the same."); return; }
    setBusy(true);
    try {
      if (isNew) await signUp({ email: f.email, password: f.password, name: f.name, upi_user_id: f.upi_user_id });
      else await signIn(f.email, f.password);
    } catch (err) {
      setError(err.status ? err.message : "Could not reach the server. Is the backend running?");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="auth-wrap">
      <div className="auth-card card">
        <div className="auth-brand">
          <svg width="34" height="34" viewBox="0 0 24 24" aria-hidden="true">
            <path d="M12 2 4 5v6c0 5 3.4 9.3 8 11 4.6-1.7 8-6 8-11V5l-8-3z" fill="#34507f" />
            <path d="m8.5 12 2.5 2.5 4.5-5" fill="none" stroke="#fff" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          <div><b>PayShield</b><div className="muted small">UPI fraud advisory</div></div>
        </div>
        <h2>{isNew ? "Create your account" : "Sign in"}</h2>
        <form onSubmit={submit} className="auth-form">
          {isNew && <label>Name<input value={f.name} onChange={set("name")} autoComplete="name" /></label>}
          <label>Email<input type="email" required value={f.email} onChange={set("email")} autoComplete="email" /></label>
          <label>Password
            <input type="password" required value={f.password} onChange={set("password")}
                   autoComplete={isNew ? "new-password" : "current-password"} />
          </label>
          {isNew && (
            <>
              <label>Repeat password<input type="password" required value={f.password2} onChange={set("password2")} autoComplete="new-password" /></label>
              <label>UPI user id <span className="muted small">(optional; demo users U0001-U1000)</span>
                <input value={f.upi_user_id} onChange={set("upi_user_id")} placeholder="e.g. U0465" />
              </label>
              <p className="muted small">At least 8 characters, with letters and numbers.</p>
            </>
          )}
          {error && <p className="error">{error}</p>}
          <button type="submit" disabled={busy}>{busy ? "Please wait..." : isNew ? "Create account" : "Sign in"}</button>
        </form>
        <p className="small auth-switch">
          {isNew ? "Already have an account? " : "New to PayShield? "}
          <a href="#" onClick={(e) => { e.preventDefault(); setError(""); setMode(isNew ? "signin" : "signup"); }}>
            {isNew ? "Sign in" : "Create an account"}
          </a>
        </p>
      </div>
      <p className="muted small auth-foot">Passwords are stored only as Argon2 hashes. Your checks are visible to you and to fraud analysts.</p>
    </div>
  );
}
