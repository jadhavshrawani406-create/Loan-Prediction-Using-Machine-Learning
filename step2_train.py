"""
STEP 2 - Train, compare and save the model
Run:  python src/step2_train.py

What happens
  1. 80/20 stratified split of train.csv  (test.csv has no labels, so it is NOT used for scoring)
  2. 5-fold cross-validation of every candidate model on the 80 % part
  3. Best model (by ROC-AUC) -> choose the decision threshold that minimises business cost
  4. Evaluate ONCE on the 20 % hold-out; refit on all labelled data; save models/loan_model.joblib
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import StratifiedKFold, cross_validate

from common import (COST_FALSE_APPROVAL, COST_FALSE_REJECTION, MODEL_DIR, RANDOM_STATE,
                    REPORT_DIR, best_threshold, build_pipeline, candidate_models,
                    get_holdout_split, load_train, metrics_at, oof_proba, split_xy)

X_tr, X_ho, y_tr, y_ho = get_holdout_split()
print(f"Train part: {len(X_tr)} rows | Hold-out: {len(X_ho)} rows\n")

# %% 1. Cross-validated comparison
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
for name, model in candidate_models().items():
    res = cross_validate(build_pipeline(model), X_tr, y_tr, cv=cv,
                         scoring=["roc_auc", "accuracy", "f1"])
    rows.append({
        "model": name,
        "cv_roc_auc": res["test_roc_auc"].mean(), "roc_auc_std": res["test_roc_auc"].std(),
        "cv_accuracy": res["test_accuracy"].mean(), "cv_f1": res["test_f1"].mean(),
    })
comparison = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False).round(4)
comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
print("5-fold CV on the training part:\n", comparison.to_string(index=False), "\n")

best_name = comparison.iloc[0]["model"]
print(f"Best model by ROC-AUC: {best_name}")

# %% 2. Threshold chosen from OUT-OF-FOLD predictions (no peeking at the hold-out)
oof = oof_proba(lambda: build_pipeline(candidate_models()[best_name]), X_tr, y_tr)
thr, grid, costs = best_threshold(y_tr, oof)
print(f"Cost assumption: false approval = {COST_FALSE_APPROVAL}, false rejection = {COST_FALSE_REJECTION}")
print(f"Chosen decision threshold: {thr:.2f}  (default would be 0.50)\n")

plt.figure(figsize=(6, 4))
plt.plot(grid, costs, color="#4f81bd")
plt.axvline(thr, color="#c0504d", ls="--", label=f"chosen = {thr:.2f}")
plt.xlabel("Approval threshold"); plt.ylabel("Expected cost per applicant")
plt.title("Cost vs threshold (out-of-fold)"); plt.legend(); plt.tight_layout()
plt.savefig(REPORT_DIR / "threshold_cost_curve.png", dpi=150); plt.close()

# %% 3. Final evaluation on the untouched hold-out
pipe = build_pipeline(candidate_models()[best_name]).fit(X_tr, y_tr)
p_ho = pipe.predict_proba(X_ho)[:, 1]
report = pd.DataFrame([metrics_at(y_ho, p_ho, 0.5), metrics_at(y_ho, p_ho, thr)],
                      index=["default threshold 0.50", f"cost-tuned threshold {thr:.2f}"]).round(4)
report.to_csv(REPORT_DIR / "holdout_metrics.csv")
print("Hold-out results:\n", report.to_string(), "\n")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ConfusionMatrixDisplay.from_predictions(y_ho, (p_ho >= thr).astype(int), ax=ax[0],
                                        display_labels=["Rejected", "Approved"], cmap="Blues")
ax[0].set_title(f"Confusion matrix (threshold {thr:.2f})")
RocCurveDisplay.from_predictions(y_ho, p_ho, ax=ax[1], name=best_name)
ax[1].plot([0, 1], [0, 1], "k--", lw=1); ax[1].set_title("ROC curve (hold-out)")
plt.tight_layout(); plt.savefig(REPORT_DIR / "holdout_confusion_roc.png", dpi=150); plt.close()

# %% 3b. Naive baselines - the ML model must beat these to be worth anything
# These need no training, so we can score them on all 614 labelled rows.
X_lab, y_lab = split_xy(load_train())
always_approve = np.ones(len(y_lab))
credit_rule = (X_lab["Credit_History"].fillna(1) == 1).astype(float).values   # approve iff good credit
baselines = pd.DataFrame(
    [metrics_at(y_lab, always_approve, 0.5), metrics_at(y_lab, credit_rule, 0.5)],
    index=["always approve", "rule: approve iff Credit_History = 1"]).round(4).drop(columns="threshold")
baselines.to_csv(REPORT_DIR / "baselines.csv")
print("Naive baselines on all 614 labelled rows:\n", baselines.to_string(), "\n")

# %% 4. Refit on ALL labelled data and save
X_all, y_all = split_xy(load_train())
final = build_pipeline(candidate_models()[best_name]).fit(X_all, y_all)
joblib.dump(final, MODEL_DIR / "loan_model.joblib")
(MODEL_DIR / "meta.json").write_text(json.dumps({
    "model": best_name, "threshold": thr,
    "cost_false_approval": COST_FALSE_APPROVAL, "cost_false_rejection": COST_FALSE_REJECTION,
    "trained_on_rows": int(len(X_all)),
}, indent=2))
print(f"Saved -> {MODEL_DIR / 'loan_model.joblib'}")
