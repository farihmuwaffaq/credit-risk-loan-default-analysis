"""Credit-risk scoring model: train, evaluate, explain, score.

Reproducible replacement for the original ID/X notebook's model on the
synthetic dataset (the original `loan_data_2007_2014.csv` is not redistributable).

- Split: stratified 80/20 train/test (random_state=42)
- Baseline: DummyClassifier (most_frequent) for reference
- Model: scikit-learn Pipeline (OneHot + StandardScaler + LogisticRegression, class_weight=balanced)
- Validation: 5-fold stratified cross-validation ROC-AUC on train
- Metrics: ROC-AUC, KS, precision/recall/F1, confusion matrix, PR-AUC
- Calibration: Brier score + reliability curve
- Threshold sensitivity and hypothetical business cost analysis
- Outputs: metrics.json, plots (ROC, PR, confusion, calibration), model artifact
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "credit_risk_synthetic.csv"
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)

CAT = ["term", "grade", "home_ownership", "purpose"]
NUM = ["loan_amnt", "int_rate", "emp_length_years", "annual_inc", "dti",
       "delinq_2yrs", "open_acc", "revol_util", "loan_to_income"]
TARGET = "bad_flag"

# Hypothetical business cost assumptions (per loan, synthetic illustration only).
COST_FN = 5.0   # approving a loan that defaults: lost principal proxy
COST_FP = 1.0   # rejecting a good applicant: lost margin / opportunity cost

def ks_stat(y_true, y_proba) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    return float(np.max(tpr - fpr))

def build_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM),
    ])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    return Pipeline([("pre", pre), ("clf", clf)])

def main() -> dict:
    df = pd.read_csv(DATA)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = build_pipeline()
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

    # Baseline + cross-validation (train set only; no test leakage)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_auc = float(roc_auc_score(y_test, baseline.predict_proba(X_test)[:, 1]))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(build_pipeline(), X_train, y_train, cv=cv, scoring="roc_auc")

    # Calibration
    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=8, strategy="quantile")
    brier = float(brier_score_loss(y_test, proba))

    # Threshold sensitivity + hypothetical business cost
    thresholds = [round(t, 2) for t in np.arange(0.1, 0.91, 0.05)]
    rows = []
    for t in thresholds:
        p = (proba >= t).astype(int)
        c_tn, c_fp, c_fn, c_tp = confusion_matrix(y_test, p).ravel()
        cost = c_fn * COST_FN + c_fp * COST_FP
        rows.append({
            "threshold": t, "tp": int(c_tp), "fp": int(c_fp), "fn": int(c_fn), "tn": int(c_tn),
            "precision": float(precision_score(y_test, p, zero_division=0)),
            "recall": float(recall_score(y_test, p, zero_division=0)),
            "f1": float(f1_score(y_test, p, zero_division=0)),
            "approval_rate": float(1 - p.mean()),
            "hypothetical_cost": float(cost),
        })
    thr = pd.DataFrame(rows)
    best = thr.loc[thr["hypothetical_cost"].idxmin()].to_dict()
    thr.to_csv(ART / "threshold_sensitivity.csv", index=False)

    metrics = {
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "bad_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "ks": ks_stat(y_test, proba),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "precision_at_0.5": float(precision_score(y_test, pred, zero_division=0)),
        "recall_at_0.5": float(recall_score(y_test, pred, zero_division=0)),
        "f1_at_0.5": float(f1_score(y_test, pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "baseline_dummy_roc_auc": baseline_auc,
        "cv_5fold_roc_auc_mean": float(cv_auc.mean()),
        "cv_5fold_roc_auc_std": float(cv_auc.std()),
        "brier_score": brier,
        "cost_assumptions": {"cost_false_negative": COST_FN, "cost_false_positive": COST_FP},
        "best_threshold_by_cost": best,
        "model": "LogisticRegression (class_weight=balanced)",
        "dataset": "synthetic (seed=42) — NOT real borrower data",
    }

    names = model.named_steps["pre"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_[0]
    imp = sorted(zip(names, coefs), key=lambda t: t[1], reverse=True)
    metrics["top_risk_drivers"] = [{"feature": n, "coef": round(float(c), 3)} for n, c in imp[:8]]
    metrics["top_protective_drivers"] = [{"feature": n, "coef": round(float(c), 3)} for n, c in imp[-5:]]

    joblib.dump(model, ART / "credit_risk_model.joblib")
    pd.DataFrame({"y_true": y_test, "y_proba": proba}).to_csv(ART / "test_predictions.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    GREEN, INK, MUTED, AMBER = "#0d6b48", "#101714", "#6e7974", "#8d601c"
    fpr, tpr, _ = roc_curve(y_test, proba)
    fig, ax = plt.subplots(figsize=(6, 5), dpi=130)
    ax.plot(fpr, tpr, color=GREEN, lw=2.4, label=f"ROC (AUC={metrics['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1, label="Random")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve — credit risk (synthetic)", color=INK)
    ax.legend(loc="lower right", frameon=False); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(ART / "roc_curve.png"); plt.close(fig)

    prec, rec, _ = precision_recall_curve(y_test, proba)
    fig, ax = plt.subplots(figsize=(6, 5), dpi=130)
    ax.plot(rec, prec, color=GREEN, lw=2.4, label=f"PR (AP={metrics['pr_auc']:.3f})")
    ax.axhline(y_test.mean(), ls="--", color=MUTED, lw=1, label=f"Base rate ({y_test.mean():.1%})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve", color=INK)
    ax.legend(loc="upper right", frameon=False); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(ART / "pr_curve.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.4), dpi=130)
    cm = np.array([[tn, fp], [fn, tp]])
    ax.imshow(cm, cmap="Greens")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=INK, fontsize=13)
    ax.set_xticks([0, 1], ["Pred good", "Pred bad"]); ax.set_yticks([0, 1], ["Actual good", "Actual bad"])
    ax.set_title("Confusion matrix @ 0.5", color=INK)
    fig.tight_layout(); fig.savefig(ART / "confusion_matrix.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.6), dpi=130)
    ax.plot(mean_pred, frac_pos, "o-", color=GREEN, lw=2, label=f"Model (Brier={brier:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1, label="Perfect calibration")
    ax.set_xlabel("Mean predicted bad probability"); ax.set_ylabel("Observed bad rate")
    ax.set_title("Calibration curve (quantile bins)", color=INK)
    ax.legend(loc="upper left", frameon=False); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(ART / "calibration_curve.png"); plt.close(fig)

    bands = pd.cut(proba, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0], labels=["<20%", "20-40%", "40-60%", "60-80%", "80%+"])
    band_df = pd.DataFrame({"band": bands, "bad": y_test.values, "proba": proba})
    band_tbl = band_df.groupby("band", observed=False).agg(loans=("bad", "size"), bad_rate=("bad", "mean"), avg_score=("proba", "mean")).reset_index()
    band_tbl["band"] = band_tbl["band"].astype(str)
    band_tbl.to_csv(ART / "risk_bands.csv", index=False)
    metrics["risk_bands"] = band_tbl.to_dict(orient="records")

    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics

if __name__ == "__main__":
    m = main()
    print(json.dumps({k: m[k] for k in ["roc_auc", "ks", "pr_auc", "precision_at_0.5", "recall_at_0.5", "f1_at_0.5",
                                        "confusion_matrix", "baseline_dummy_roc_auc", "cv_5fold_roc_auc_mean",
                                        "cv_5fold_roc_auc_std", "brier_score", "best_threshold_by_cost"]}, indent=2))
