"""
common.py - shared helpers used by every step of the project.

Keeping feature engineering INSIDE the sklearn Pipeline means the saved model
accepts the raw applicant form (income, loan amount, ...) directly. That is what
makes the Streamlit app and the counterfactual search simple and leak-free.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ----------------------------------------------------------------- paths / constants
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
for _p in (MODEL_DIR, REPORT_DIR):
    _p.mkdir(exist_ok=True)

TARGET = "Loan_Status"
ID_COL = "Loan_ID"
RANDOM_STATE = 42

# Attributes we audit for fairness. They are NOT used by the final model.
SENSITIVE = ["Gender", "Married"]

# Business assumption (change it and re-run step 2): approving an applicant the bank
# would have rejected is treated as 2x worse than rejecting one the bank approved.
COST_FALSE_APPROVAL = 2.0
COST_FALSE_REJECTION = 1.0

# Feature groups (after engineering)
NUM_COLS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
            "Dependents", "TotalIncome", "EMI", "EMI_to_Income",
            "LoanAmount_log", "TotalIncome_log"]
FLAG_COLS = ["Credit_History", "Credit_History_Missing"]
CAT_COLS = ["Education", "Self_Employed", "Property_Area"]


# ----------------------------------------------------------------- data loading
def load_train() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "train.csv")


def load_test() -> pd.DataFrame:
    """test.csv has NO Loan_Status column, so it can only be used for predictions."""
    return pd.read_csv(DATA_DIR / "test.csv")


def split_xy(df: pd.DataFrame):
    X = df.drop(columns=[TARGET, ID_COL], errors="ignore")
    y = (df[TARGET] == "Y").astype(int) if TARGET in df.columns else None
    return X, y


def get_holdout_split(test_size: float = 0.2):
    """Stratified train / hold-out split of the labelled data (train.csv)."""
    X, y = split_xy(load_train())
    return train_test_split(X, y, test_size=test_size, stratify=y,
                            random_state=RANDOM_STATE)


# ----------------------------------------------------------------- feature engineering
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features. Works on raw rows from train.csv, test.csv or the app."""
    df = df.copy()
    # "3+" -> 3 ; anything unreadable -> NaN (imputed later)
    df["Dependents"] = pd.to_numeric(
        df["Dependents"].astype(str).str.replace("+", "", regex=False), errors="coerce")
    df["Credit_History_Missing"] = df["Credit_History"].isna().astype(int)
    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    term = df["Loan_Amount_Term"].replace(0, np.nan)
    df["EMI"] = df["LoanAmount"] * 1000 / term            # LoanAmount is in thousands
    df["EMI_to_Income"] = df["EMI"] / df["TotalIncome"].replace(0, np.nan)
    df["LoanAmount_log"] = np.log1p(df["LoanAmount"])
    df["TotalIncome_log"] = np.log1p(df["TotalIncome"])
    return df


def build_pipeline(model, use_sensitive: bool = False) -> Pipeline:
    """engineer -> impute/scale/encode -> model.  One object, raw rows in, probability out."""
    cat_cols = CAT_COLS + (SENSITIVE if use_sensitive else [])
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), NUM_COLS),
            ("flag", SimpleImputer(strategy="most_frequent"), FLAG_COLS),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False))]), cat_cols),
        ],
        verbose_feature_names_out=False,
    )
    prep.set_output(transform="pandas")
    return Pipeline([("fe", FunctionTransformer(engineer, validate=False)),
                     ("prep", prep),
                     ("clf", model)])


def candidate_models() -> dict:
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=5, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=2, learning_rate=0.05, random_state=RANDOM_STATE),
    }
    try:                                    # optional: only used if xgboost is installed
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
            eval_metric="logloss", random_state=RANDOM_STATE)
    except ImportError:
        pass
    return models


# ----------------------------------------------------------------- evaluation helpers
def oof_proba(make_pipe, X, y, n_splits=5, weight_fn=None) -> np.ndarray:
    """Out-of-fold P(approved) for every row - each row is predicted by a model that
    never saw it. weight_fn(X_train, y_train) -> sample weights (used for reweighing)."""
    oof = np.zeros(len(X))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    for tr, va in skf.split(X, y):
        pipe = make_pipe()
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        if weight_fn is None:
            pipe.fit(X_tr, y_tr)
        else:
            pipe.fit(X_tr, y_tr, clf__sample_weight=weight_fn(X_tr, y_tr))
        oof[va] = pipe.predict_proba(X.iloc[va])[:, 1]
    return oof


def metrics_at(y_true, proba, threshold=0.5) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 2),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def expected_cost(y_true, proba, threshold) -> float:
    pred = (np.asarray(proba) >= threshold).astype(int)
    y = np.asarray(y_true)
    false_approvals = ((pred == 1) & (y == 0)).sum()
    false_rejections = ((pred == 0) & (y == 1)).sum()
    return (COST_FALSE_APPROVAL * false_approvals
            + COST_FALSE_REJECTION * false_rejections) / len(y)


def best_threshold(y_true, proba):
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    costs = np.array([expected_cost(y_true, proba, t) for t in grid])
    # Many thresholds often tie for the minimum cost (a flat "plateau"). Take the middle
    # of that plateau instead of its edge, so the choice is stable.
    plateau = grid[costs <= costs.min() + 1e-9]
    return float(np.round(np.median(plateau), 2)), grid, costs


def reweighing_weights(groups: pd.Series, y: pd.Series) -> np.ndarray:
    """Kamiran & Calders 'reweighing': weight = P(group) * P(label) / P(group, label).
    Up-weights (group, label) combinations that are rarer than independence predicts."""
    g = groups.fillna("Unknown").reset_index(drop=True)
    yy = pd.Series(np.asarray(y)).reset_index(drop=True)
    n = len(yy)
    w = np.ones(n)
    for grp in g.unique():
        for lab in yy.unique():
            mask = (g == grp) & (yy == lab)
            if mask.sum() > 0:
                w[mask.values] = ((g == grp).mean() * (yy == lab).mean()) / (mask.sum() / n)
    return w
