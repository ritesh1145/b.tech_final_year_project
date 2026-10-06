"""
explain_global.py - global SHAP explanations of the full (A+B+C) XGBoost model on the TEST period.
Writes docs/images/shap_summary.png (beeswarm) and docs/images/shap_bar.png (mean |SHAP|).
Run:  python ml/explain_global.py
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

b = joblib.load("ml/models/xgb_abc.joblib")
df = pd.read_csv("data/processed/features.csv", parse_dates=["timestamp"])
day = (df.timestamp - df.timestamp.min()).dt.days
X = df.loc[day >= 75, b["features"]]

sv = shap.TreeExplainer(b["model"])(X)
shap.plots.beeswarm(sv, max_display=15, show=False)
plt.title("SHAP summary - full model, test period")
plt.tight_layout(); plt.savefig("docs/images/shap_summary.png", dpi=150); plt.close()
shap.plots.bar(sv, max_display=15, show=False)
plt.title("Mean |SHAP value| - which features matter most")
plt.tight_layout(); plt.savefig("docs/images/shap_bar.png", dpi=150); plt.close()

imp = pd.Series(abs(sv.values).mean(0), index=b["features"]).sort_values(ascending=False).head(10).round(3)
print(imp.to_string())
print("saved docs/images/shap_summary.png and shap_bar.png")
