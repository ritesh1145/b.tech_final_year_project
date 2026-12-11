import { lazy, Suspense } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import Analyze from "./pages/Analyze";
import Alerts from "./pages/Alerts";
import History from "./pages/History";
import Review from "./pages/Review";
import Graph from "./pages/Graph";
import "./App.css";

const Trends = lazy(() => import("./pages/Trends"));   // recharts is big: load it only on this page

const PAGES = [
  ["/", "Analyze"],
  ["/alerts", "Live alerts"],
  ["/history", "History"],
  ["/review", "Review queue"],
  ["/graph", "Graph view"],
  ["/trends", "Trends & models"],
];

export default function App() {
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
        {PAGES.map(([to, label]) => (
          <NavLink key={to} to={to} end={to === "/"}>{label}</NavLink>
        ))}
      </nav>
      <Routes>
        <Route path="/" element={<Analyze />} />
        <Route path="/alerts" element={<Alerts />} />
        <Route path="/history" element={<History />} />
        <Route path="/review" element={<Review />} />
        <Route path="/graph" element={<Graph />} />
        <Route path="/trends" element={<Suspense fallback={<p className="page muted">Loading…</p>}><Trends /></Suspense>} />
        <Route path="*" element={<Analyze />} />
      </Routes>
    </>
  );
}
