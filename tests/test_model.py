"""Tests for the credit-risk scoring model and dataset contract."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "credit_risk_synthetic.csv"
METRICS = ROOT / "artifacts" / "metrics.json"
MODEL = ROOT / "artifacts" / "credit_risk_model.joblib"


def test_dataset_contract():
    df = pd.read_csv(DATA)
    assert len(df) == 8000
    assert {"loan_amnt", "int_rate", "grade", "dti", "revol_util", "bad_flag"} <= set(df.columns)
    assert set(df["bad_flag"].unique()) == {0, 1}
    assert 0.05 < df["bad_flag"].mean() < 0.35
    assert df.isna().sum().sum() == 0


def test_metrics_quality_gate():
    m = json.loads(METRICS.read_text(encoding="utf-8"))
    # Minimum acceptable on synthetic demo data; documented in README
    assert m["roc_auc"] >= 0.70
    assert m["ks"] >= 0.30
    assert 0 < m["precision_at_0.5"] < 1 and 0 < m["recall_at_0.5"] < 1
    assert sum(m["confusion_matrix"].values()) == m["n_test"]


def test_risk_bands_monotonic():
    m = json.loads(METRICS.read_text(encoding="utf-8"))
    rates = [b["bad_rate"] for b in m["risk_bands"]]
    # higher score band must have higher observed bad rate (monotonic)
    assert all(rates[i] <= rates[i + 1] for i in range(len(rates) - 1))


def test_model_artifact_scores_single_row():
    import joblib
    model = joblib.load(MODEL)
    df = pd.read_csv(DATA).drop(columns=["bad_flag"]).head(3)
    proba = model.predict_proba(df)[:, 1]
    assert len(proba) == 3 and all(0 <= p <= 1 for p in proba)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
