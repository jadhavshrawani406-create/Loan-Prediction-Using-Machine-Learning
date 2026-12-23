"""
STEP 3 - Explainability: WHY does the model approve or reject?
Run:  python src/step3_explain.py

Part A  permutation importance  (scikit-learn only, always runs)
Part B  SHAP global + local explanations (needs `pip install shap`)

To keep the explanation honest we re-fit the chosen model on the 80 % training part and
explain its behaviour on the 20 % hold-out.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

import explain
from common import (CAT_COLS, MODEL_DIR, RANDOM_STATE, REPORT_DIR, build_pipeline,
                    candidate_models, get_holdout_split)

OUT = REPORT_DIR / "explain"
OUT.mkdir(exist_ok=True)

meta = json.loads((MODEL_DIR / "meta.json").read_text())
X_tr, X_ho, y_tr, y_ho = get_holdout_split()
pipe = build_pipeline(candidate_models()[meta["model"]]).fit(X_tr, y_tr)

# %% Part A - permutation importance on the RAW input columns the model actually uses
used = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
        "Dependents", "Credit_History"] + CAT_COLS
res = permutation_importance(pipe, X_ho, y_ho, scoring="roc_auc", n_repeats=30,
                             random_state=RANDOM_STATE)
imp = pd.Series(res.importances_mean, index=X_ho.columns)[used].sort_values()
imp.plot.barh(figsize=(7, 4.5), color="#4f81bd")
plt.xlabel("Drop in ROC-AUC when the column is shuffled")
plt.title("Permutation importance (hold-out)")
plt.tight_layout(); plt.savefig(OUT / "permutation_importance.png", dpi=150); plt.close()
print("Permutation importance (bigger = model relies on it more):")
print(imp.sort_values(ascending=False).round(4).to_string(), "\n")

# %% Part B - SHAP
if not explain.shap_available():
    print("SHAP not installed -> skipping Part B.  Run:  pip install shap   and re-run this file.")
else:
    import shap

    explainer_pre = explain.make_explainer(pipe, X_tr)
    sv = explain.explain(explainer_pre, X_ho)

    shap.plots.beeswarm(sv, show=False, max_display=12)          # global: direction + size
    plt.tight_layout(); plt.savefig(OUT / "shap_beeswarm.png", dpi=150, bbox_inches="tight"); plt.close()

    shap.plots.bar(sv, show=False, max_display=12)               # global: mean |SHAP|
    plt.tight_layout(); plt.savefig(OUT / "shap_bar.png", dpi=150, bbox_inches="tight"); plt.close()

    # local: one rejected and one approved applicant from the hold-out
    proba = pipe.predict_proba(X_ho)[:, 1]
    for label, idx in (("rejected", int((proba < meta["threshold"]).argmax())),
                       ("approved", int((proba >= meta["threshold"]).argmax()))):
        shap.plots.waterfall(sv[idx], show=False, max_display=10)
        plt.title(f"Why applicant #{idx} was {label} (P(approve)={proba[idx]:.2f})")
        plt.tight_layout(); plt.savefig(OUT / f"shap_waterfall_{label}.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Top drivers for the {label} example:", explain.top_reasons(sv, idx))
    print(f"SHAP figures saved to {OUT}")
