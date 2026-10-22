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
        <span className="brand">UPI Fraud XAI</span>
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
