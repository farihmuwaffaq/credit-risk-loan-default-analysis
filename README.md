# Credit Risk Loan Default Analysis

Reproducible credit-risk scoring sandbox built from the ID/X Project-Based Internship
final task. The original LendingClub-style dataset (`loan_data_2007_2014.csv`) is
**not included** (not redistributable), so this repository ships a deterministic
synthetic dataset with the same business shape and a documented modeling pipeline.

> **Important:** All model metrics in this README are produced from **synthetic data**.
> They demonstrate the modeling workflow; they are not claims about the original
> ID/X dataset or any real lender portfolio.

---

## What this project does

1. **Synthetic data generation** — `scripts/generate_data.py` creates a deterministic
   8,000-row credit dataset with features commonly used in loan default prediction.
2. **Model training** — `scripts/train_model.py` builds a reproducible scikit-learn
   pipeline (preprocessing + LogisticRegression with class balancing).
3. **Evaluation** — ROC-AUC, KS, PR-AUC, precision/recall/F1, confusion matrix,
   risk-score banding, and feature coefficients for business interpretation.
4. **Artifact outputs** — model artifact, metrics JSON, ROC/PR/confusion plots,
   test predictions, and risk-band table.
5. **Tests** — `tests/test_model.py` validates the dataset contract, model quality
   gate, monotonic risk bands, and artifact loading.

---

## Repository layout

```text
data/
  credit_risk_synthetic.csv     # synthetic dataset (seed=42, n=8000)
docs/
  data_dictionary.md            # feature and target definitions
scripts/
  generate_data.py              # deterministic synthetic data generator
  train_model.py                # train, evaluate, save model + artifacts
  predict.py                    # score a single applicant (CLI)
tests/
  test_model.py                 # pytest contract + quality-gate tests
artifacts/
  credit_risk_model.joblib      # trained model
  metrics.json                  # all evaluation metrics
  roc_curve.png                 # ROC plot
  pr_curve.png                  # Precision-Recall plot
  confusion_matrix.png          # confusion matrix at 0.5 cutoff
  test_predictions.csv          # out-of-fold predictions on test set
  risk_bands.csv                # score-band vs observed bad rate
```

---

## Run the pipeline

```bash
python scripts/generate_data.py       # create data/credit_risk_synthetic.csv
python scripts/train_model.py         # train model and write artifacts/
python -m pytest tests/ -q            # run contract + quality-gate tests
python scripts/predict.py             # print an example scored application
```

## Latest results (synthetic data, seed=42)

| Metric | Value |
|---|---|
| Test rows | 1,600 |
| Bad rate | 14.1% |
| ROC-AUC | 0.714 |
| KS | 0.309 |
| PR-AUC | 0.317 |
| Precision @ 0.5 | 0.233 |
| Recall @ 0.5 | 0.633 |
| F1 @ 0.5 | 0.340 |
| Confusion matrix (0.5 cutoff) | TN=902, FP=472, FN=83, TP=143 |
| Baseline (most-frequent) ROC-AUC | 0.500 |
| 5-fold CV ROC-AUC (train) | 0.680 ± 0.010 |
| Brier score (calibration) | 0.219 |
| Best threshold by hypothetical cost (FN=5x FP) | 0.60 → cost 855, precision 0.308, recall 0.442 |

## Threshold trade-offs and business interpretation

At the default 0.5 cutoff with `class_weight=balanced`, the model catches ~63% of
bad loans at low precision (0.23): almost half of flagged applications are
false positives. Raising the threshold to 0.60 minimises a hypothetical cost of
FN=5, FP=1 per loan, approving ~80% of applicants. Every threshold is a
trade-off between missed defaults (false negatives) and rejected good
applicants (false positives); `artifacts/threshold_sensitivity.csv` documents
precision, recall, F1, approval rate, and cost for each cutoff.

Top risk drivers (logistic-regression coefficients):

- Lower credit grade (`G`, `F`, `E`)
- `purpose = small_business`
- Longer term (`60 months`)
- Higher revolving utilization (`revol_util`)
- Higher debt-to-income (`dti`)
- Renter vs. owner

Protective drivers: `grade A/B`, `36-month term`, longer employment history.

## Target definition

`bad_flag = 1` mirrors the original ID/X notebook definition: a loan is bad if it
is charged off, defaulted, or 31+ days late.

## Limitations and responsible use

- **Synthetic data**: the dataset is generated for demonstration; the metrics do
  not describe any real lending portfolio or the original ID/X data.
- **Logistic regression simplicity**: chosen for transparency; a production
  lending model would require stronger validation, feature engineering, and
  regulatory review.
- **Not for real lending decisions**: use this repository to demonstrate
  workflow reproducibility and evaluation methodology only.
- **Class imbalance**: bad rate ~14%; precision at 0.5 is low, so any automated
  cutoff would need human review.
- **Original notebook preserved**: `Final Task_PBI_IDX_Farih Muwaffaq.ipynb`
  remains untouched as the historical internship artifact; the scripts are a
  separate reconstructed synthetic demonstration.

## License

MIT — shared as a portfolio piece.
