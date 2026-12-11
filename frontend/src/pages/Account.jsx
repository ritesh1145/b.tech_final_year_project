import { useState } from "react";
import { useAuth } from "../auth";
import { changePassword, deleteMe, updateMe } from "../services/api";
import { fmtTime } from "../constants";

const ROLE_TEXT = {
  user: "You can check payments and SMS and see your own checks.",
  analyst: "You can also see every check: live alerts, review queue, graph view and trends.",
  admin: "You can also manage accounts and roles.",
};

export default function Account() {
  const { user, setUser, signOut } = useAuth();
  const [p, setP] = useState({ name: user.name, upi_user_id: user.upi_user_id, device_id: user.device_id });
  const [pw, setPw] = useState({ old: "", new1: "", new2: "" });
  const [msg, setMsg] = useState({});
  const say = (k, text, bad = false) => setMsg((m) => ({ ...m, [k]: { text, bad } }));

  const saveProfile = async (e) => {
    e.preventDefault();
    try { setUser(await updateMe(p)); say("profile", "Saved."); }
    catch (err) { say("profile", err.message, true); }
  };
  const savePassword = async (e) => {
    e.preventDefault();
    if (pw.new1 !== pw.new2) { say("pw", "The two new passwords are not the same.", true); return; }
    try {
      await changePassword(pw.old, pw.new1);
      setPw({ old: "", new1: "", new2: "" });
      say("pw", "Password changed. Other devices were signed out.");
    } catch (err) { say("pw", err.message, true); }
  };
  const remove = async () => {
    if (!window.confirm("Delete your account and every check, feedback and SMS stored for it? This cannot be undone.")) return;
    try { await deleteMe(); await signOut(); }
    catch (err) { say("del", err.message, true); }
  };
  const Note = ({ k }) => msg[k] ? <p className={msg[k].bad ? "error" : "ok small"}>{msg[k].text}</p> : null;

  return (
    <div className="page">
      <h1>My account</h1>
      <div className="card">
        <div className="account-head">
          <div className="avatar">{(user.name || user.email)[0].toUpperCase()}</div>
          <div>
            <b>{user.name || user.email}</b> <span className={`role role-${user.role}`}>{user.role}</span>
            <div className="muted small">{user.email} · member since {fmtTime(user.created_at)}</div>
          </div>
        </div>
        <p className="muted small">{ROLE_TEXT[user.role]}</p>
      </div>

      <form className="card" onSubmit={saveProfile}>
        <h3>Profile</h3>
        <div className="form-grid">
          <label>Name<input value={p.name} onChange={(e) => setP({ ...p, name: e.target.value })} /></label>
          <label>UPI user id <span className="muted small">(your payment history for the checks)</span>
            <input value={p.upi_user_id} onChange={(e) => setP({ ...p, upi_user_id: e.target.value })} placeholder="e.g. U0465" />
          </label>
          <label>Device id<input value={p.device_id} onChange={(e) => setP({ ...p, device_id: e.target.value })} placeholder="e.g. D0465" /></label>
        </div>
        <Note k="profile" />
        <button type="submit">Save profile</button>
      </form>

      <form className="card" onSubmit={savePassword}>
        <h3>Change password</h3>
        <div className="form-grid">
          <label>Current password<input type="password" required value={pw.old} onChange={(e) => setPw({ ...pw, old: e.target.value })} autoComplete="current-password" /></label>
          <label>New password<input type="password" required value={pw.new1} onChange={(e) => setPw({ ...pw, new1: e.target.value })} autoComplete="new-password" /></label>
          <label>Repeat new password<input type="password" required value={pw.new2} onChange={(e) => setPw({ ...pw, new2: e.target.value })} autoComplete="new-password" /></label>
        </div>
        <Note k="pw" />
        <button type="submit">Change password</button>
      </form>

      <div className="card">
        <h3>Session and data</h3>
        <div className="row">
          <button className="ghost" onClick={signOut}>Sign out</button>
          <button className="ghost danger" onClick={remove}>Delete my account and data</button>
        </div>
        <Note k="del" />
      </div>
    </div>
  );
}
