import { useEffect } from "react";
import RiskCard from "./RiskCard";
import { fmtTime } from "../constants";

// Full RiskCard for one stored check, shown over the page. Esc or a click outside closes it.
export default function CaseModal({ result, onClose, onSaved }) {
  useEffect(() => {
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  if (!result) return null;
  return (
    <div className="modal-bg" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <span className="muted small">{result.created_at ? fmtTime(result.created_at) : ""}</span>
          <button className="ghost" onClick={onClose}>Close</button>
        </div>
        {result.sms_text && (
          <p className={`sms ${result.sms_deleted ? "muted" : ""}`}>{result.sms_text}</p>
        )}
        <RiskCard result={result} onSaved={onSaved} />
      </div>
    </div>
  );
}
