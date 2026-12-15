"""Score a single applicant (or the sample rows) with the trained model.

Usage: python scripts/predict.py
"""
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
model = joblib.load(ROOT / "artifacts" / "credit_risk_model.joblib")
df = pd.read_csv(ROOT / "data" / "credit_risk_synthetic.csv").drop(columns=["bad_flag"]).head(3)
proba = model.predict_proba(df)[:, 1]

out = df.copy()
out["default_probability"] = [round(float(p), 4) for p in proba]
out["risk_band"] = pd.cut(proba, bins=[0, .2, .4, .6, .8, 1], labels=["<20%", "20-40%", "40-60%", "60-80%", "80%+"])
print(out[["loan_amnt", "term", "grade", "dti", "revol_util", "default_probability", "risk_band"]].to_string(index=False))
