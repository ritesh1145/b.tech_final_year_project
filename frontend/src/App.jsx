import { lazy, Suspense } from "react";
import { Navigate, NavLink, Route, Routes } from "react-router-dom";
import Analyze from "./pages/Analyze";
import Alerts from "./pages/Alerts";
import History from "./pages/History";
import Review from "./pages/Review";
import Graph from "./pages/Graph";
import Login from "./pages/Login";
import Account from "./pages/Account";
import Users from "./pages/Users";
import { AuthProvider, useAuth } from "./auth";
import "./App.css";

const Trends = lazy(() => import("./pages/Trends"));   // recharts is big: load it only on this page

// [path, label, element, role needed]
const PAGES = [
  ["/", "Analyze", <Analyze />, "user"],
  ["/alerts", "Live alerts", <Alerts />, "analyst"],
  ["/history", "History", <History />, "user"],
  ["/review", "Review queue", <Review />, "analyst"],
  ["/graph", "Graph view", <Graph />, "analyst"],
  ["/trends", "Trends & models",
    <Suspense fallback={<p className="page muted">Loading…</p>}><Trends /></Suspense>, "analyst"],
  ["/users", "Users", <Users />, "admin"],
];

function Shell() {
  const { user, loading, can } = useAuth();
  if (loading) return <p className="page muted">Loading…</p>;
  if (!user) return <Login />;
  const pages = PAGES.filter(([, , , role]) => can(role));
  return (
    <>
      <nav className="nav">
        <span className="brand">
          <svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true">
            <path d="M12 2 4 5v6c0 5 3.4 9.3 8 11 4.6-1.7 8-6 8-11V5l-8-3z" fill="#8fa3c4" />
            <path d="m8.5 12 2.5 2.5 4.5-5" fill="none" stroke="#fff" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          PayShield <small>UPI fraud advisory</small>
        </span>
        {pages.map(([to, label]) => (
          <NavLink key={to} to={to} end={to === "/"}>{label}</NavLink>
        ))}
        <NavLink to="/account" className="nav-user" title={user.email}>
          <span className="avatar sm">{(user.name || user.email)[0].toUpperCase()}</span>
          {user.name || user.email.split("@")[0]}
          <span className={`role role-${user.role}`}>{user.role}</span>
        </NavLink>
      </nav>
      <Routes>
        {pages.map(([to, , el]) => <Route key={to} path={to} element={el} />)}
        <Route path="/account" element={<Account />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </>
  );
}

export default function App() {
  return <AuthProvider><Shell /></AuthProvider>;
}
