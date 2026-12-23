"""
explain.py - thin wrapper around SHAP so step 3 and the Streamlit app share one code path.

We explain the *model* (last pipeline step) on the *pre-processed* features, so every bar
in a SHAP chart is a readable feature such as Credit_History or EMI_to_Income.
"""
import numpy as np
import pandas as pd

try:
    import shap
except ImportError:          # the project still runs without SHAP; only the plots are skipped
    shap = None


def shap_available() -> bool:
    return shap is not None


def make_explainer(pipe, X_background_raw: pd.DataFrame, n_background: int = 100):
    """Model-agnostic SHAP explainer for P(approved). Works for LR, RF, GB and XGBoost."""
    pre = pipe[:-1]                                   # engineer + impute/scale/encode
    clf = pipe.named_steps["clf"]
    bg = pre.transform(X_background_raw)
    cols = list(bg.columns)
    bg = shap.sample(bg, min(n_background, len(bg)), random_state=42)

    def predict_approved(arr):
        return clf.predict_proba(pd.DataFrame(arr, columns=cols))[:, 1]

    return shap.Explainer(predict_approved, bg), pre


def explain(explainer_pre, X_raw: pd.DataFrame):
    """Return a shap.Explanation (values in 'probability points') for the given raw rows."""
    explainer, pre = explainer_pre
    return explainer(pre.transform(X_raw))


def top_reasons(explanation, i: int = 0, k: int = 3):
    """Plain-English (feature, direction, size) for the k biggest drivers of one prediction."""
    vals = np.asarray(explanation.values[i])
    names = explanation.feature_names
    order = np.argsort(-np.abs(vals))[:k]
    return [(names[j], "raises" if vals[j] > 0 else "lowers", float(abs(vals[j]))) for j in order]
