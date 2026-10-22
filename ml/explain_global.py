"""
explain_global.py - global SHAP explanations of the full (A+B+C) XGBoost model on the TEST period.
Writes <out.images>/shap_summary.png (beeswarm) and shap_bar.png (mean |SHAP|).
Run:  python ml/explain_global.py
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

from config import path, split_masks

IMG = path("out", "images")
b = joblib.load(f"{path('out', 'models')}/xgb_abc.joblib")
df = pd.read_csv(path("data", "features"), parse_dates=["timestamp"])
X = df.loc[split_masks(df.timestamp)[2], b["features"]]

sv = shap.TreeExplainer(b["model"])(X)
shap.plots.beeswarm(sv, max_display=15, show=False)
plt.title("SHAP summary - full model, test period")
plt.tight_layout(); plt.savefig(f"{IMG}/shap_summary.png", dpi=150); plt.close()
shap.plots.bar(sv, max_display=15, show=False)
plt.title("Mean |SHAP value| - which features matter most")
plt.tight_layout(); plt.savefig(f"{IMG}/shap_bar.png", dpi=150); plt.close()

imp = pd.Series(abs(sv.values).mean(0), index=b["features"]).sort_values(ascending=False).head(10).round(3)
print(imp.to_string())
print(f"saved {IMG}/shap_summary.png and shap_bar.png")
