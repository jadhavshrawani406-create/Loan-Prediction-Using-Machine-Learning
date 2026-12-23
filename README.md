# Loan-Prediction-Using-Machine-Learning
Machine learning model that predicts loan approval eligibility based on applicant financial and personal information.



# Smart Loan Approval Prediction System

A final-year ML project that predicts loan approval — and goes beyond a plain classifier by
being **explainable**, **fairness-audited**, and **actionable** for a rejected applicant.

## What makes this "smart" (the novelty, for your mentor)

| Typical loan-prediction project | This project |
|---|---|
| Predicts Approve/Reject | Predicts **and explains** every decision (SHAP / permutation importance) |
| Picked threshold = 0.5 by default | Threshold chosen to **minimise business cost** (a bad loan approved costs more than a good one rejected) |
| Ignores bias | **Audits** approval rates and TPR by Gender / Married, with bootstrap confidence intervals, and compares 3 model variants (with sensitive features / without / without + reweighing) |
| Rejected applicant gets nothing | Generates **counterfactual recourse**: the smallest realistic change (loan amount, term, co-applicant income, credit history) that would flip the decision |
| Reports accuracy only | Reports accuracy **against naive baselines** ("always approve", "approve iff good credit") so the ML model's value is honest, not inflated |

## Project structure
```
loan-approval-prediction/
├── data/               train.csv, test.csv  (your original files)
├── src/
│   ├── common.py            shared pipeline, feature engineering, metrics, reweighing
│   ├── step1_eda.py          Step 1 - exploratory data analysis      -> reports/eda/
│   ├── step2_train.py        Step 2 - train, compare, tune threshold -> models/, reports/
│   ├── explain.py            SHAP helper (used by step 3 and the app)
│   ├── step3_explain.py      Step 3 - permutation importance + SHAP  -> reports/explain/
│   ├── step4_fairness.py     Step 4 - fairness audit + mitigation    -> reports/
│   └── counterfactual.py     "What would it take to get approved?"
├── app/app.py            Streamlit app (form -> prediction -> explanation -> recourse)
├── models/                trained pipeline (loan_model.joblib) + meta.json
├── reports/                all generated tables and figures
└── requirements.txt
```

## How to run
```bash
pip install -r requirements.txt

python src/step1_eda.py          # EDA figures
python src/step2_train.py        # trains models, picks threshold, saves the model
python src/step3_explain.py      # permutation importance + SHAP (needs `shap`)
python src/step4_fairness.py     # fairness audit

streamlit run app/app.py         # the demo app
```
Each script can be re-run independently once `models/loan_model.joblib` exists.

## Design choices worth mentioning in your report / viva
- **Feature engineering lives inside the sklearn `Pipeline`** (`common.engineer`), so the
  saved model accepts a raw applicant row directly — no separate preprocessing script to
  keep in sync with the app.
- **`test.csv` has no `Loan_Status` column** (this is the classic Analytics Vidhya
  competition split), so all evaluation uses a stratified 80/20 hold-out from `train.csv`.
  `test.csv` is only used to *generate* predictions, never to *score* the model.
- **The decision threshold is chosen on out-of-fold predictions**, not the hold-out, so the
  hold-out stays a clean, one-time check.
- **Fairness metrics use bootstrap confidence intervals** — with ~600 rows and small
  subgroups, a single point estimate of the approval-rate gap is easy to over-read.
- **Counterfactual search only varies features an applicant can act on** (loan amount, term,
  co-applicant income, credit history) — never gender, marital status, education or
  dependents, since suggesting someone change those would be both unfair and impossible.

## Current results (Random Forest, threshold ≈ 0.48)
Hold-out ROC-AUC ≈ 0.85, accuracy ≈ 0.86 — versus 0.71 accuracy for a naive
"approve iff good credit history" rule. Full tables are in `reports/`.

## Extending it further
- Swap the mitigation in Step 4 for `fairlearn`'s `ExponentiatedGradient` if you can install it.
- Cross-check `counterfactual.py` against the `dice-ml` library.
- Add a second dataset (e.g. German Credit) to test generalisation.
