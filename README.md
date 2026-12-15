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
| Confusion matrix (0.5 cutoff) | TN=902, FP=466, FN=83, TP=143 |

## Business interpretation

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

## License

MIT — shared as a portfolio piece.
