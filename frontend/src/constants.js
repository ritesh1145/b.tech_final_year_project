// Shared labels and colours for the dashboard pages. A colour always means the same thing everywhere.
export const BAND_COLORS = { Low: "#2e9e5b", Medium: "#e0a100", High: "#d63a2f", Critical: "#8e1b14" };
export const LEVELS = ["Low", "Medium", "High"];

export const CATEGORIES = {
  C1: "Collect-request scam",
  C2: "Fake payment proof",
  C3: "Phishing / KYC scam",
  C4: "Impersonation",
  C5: "QR code swap",
  C6: "Account takeover",
  C7: "Investment / job scam",
  C8: "Mule network",
  C9: "High-value anomaly",
};
// Fixed categorical order (one hue per fraud type, never re-assigned by rank).
export const CATEGORY_COLORS = {
  C1: "#2a78d6", C2: "#eb6834", C3: "#1baf7a", C4: "#eda100", C5: "#e87ba4",
  C6: "#008300", C7: "#6250d6", C8: "#e34948", C9: "#5b6470",
};
export const MODES = { text_only: "Text only", full_context: "Full context", precheck: "Precheck" };

// The backend stores naive UTC; add "Z" so the browser shows local time.
export const toDate = (iso) => new Date(/[zZ]|[+-]\d\d:\d\d$/.test(iso) ? iso : `${iso}Z`);
export const fmtTime = (iso) => (iso ? toDate(iso).toLocaleString([], { dateStyle: "short", timeStyle: "medium" }) : "-");
export const payeeOf = (h) => (h.parsed && h.parsed.vpa) || (h.ground_truth && h.ground_truth.receiver_vpa) || null;
export const bandOf = (h) => (h.severity === "Critical" ? "Critical" : h.risk_band);
