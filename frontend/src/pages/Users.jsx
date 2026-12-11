import { useEffect, useState } from "react";
import { useAuth } from "../auth";
import { listUsers, updateUser } from "../services/api";
import { fmtTime } from "../constants";

export default function Users() {
  const { user: me } = useAuth();
  const [users, setUsers] = useState([]);
  const [error, setError] = useState("");

  const load = () => listUsers().then((u) => { setUsers(u); setError(""); }).catch((e) => setError(e.message));
  useEffect(() => { load(); }, []);

  const change = async (u, data) => {
    try {
      const nu = await updateUser(u.account_id, data);
      setUsers((all) => all.map((x) => (x.account_id === nu.account_id ? nu : x)));
    } catch (e) { setError(e.message); }
  };

  return (
    <div className="page wide">
      <div className="page-head">
        <h1>Users</h1>
        <span className="count">{users.length} accounts</span>
      </div>
      <p className="muted">Roles: <b>user</b> checks payments and sees own checks, <b>analyst</b> sees every check,
        <b> admin</b> also manages accounts. Disabling an account signs it out everywhere.</p>
      {error && <p className="error">{error}</p>}
      <div className="table-wrap">
        <table className="table">
          <thead><tr><th>Name</th><th>Email</th><th>Role</th><th>UPI user id</th><th>Joined</th><th>Last sign-in</th><th>Status</th></tr></thead>
          <tbody>
            {users.map((u) => {
              const self = u.account_id === me.account_id;
              return (
                <tr key={u.account_id}>
                  <td>{u.name || "-"}{self && <span className="muted small"> (you)</span>}</td>
                  <td>{u.email}</td>
                  <td>
                    <select className="inline" value={u.role} disabled={self} onChange={(e) => change(u, { role: e.target.value })}>
                      <option value="user">user</option><option value="analyst">analyst</option><option value="admin">admin</option>
                    </select>
                  </td>
                  <td>{u.upi_user_id || "-"}</td>
                  <td className="nowrap">{fmtTime(u.created_at)}</td>
                  <td className="nowrap">{fmtTime(u.last_login)}</td>
                  <td>
                    <button className={u.active ? "ghost" : "ghost danger"} disabled={self}
                            onClick={() => change(u, { active: !u.active })}>
                      {u.active ? "Active" : "Disabled"}
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
