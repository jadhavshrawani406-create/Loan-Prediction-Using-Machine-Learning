"""
counterfactual.py - "What would it take to get approved?"

For a rejected applicant we search a grid of REALISTIC changes to the things an applicant can
actually influence, ask the trained model about every combination in one batch, keep the ones
that flip the decision to "approved" and rank them by an 'effort score' (smaller = easier).

Actionable features:  LoanAmount (ask for less), Loan_Amount_Term (longer/shorter tenure),
                      CoapplicantIncome (add a co-applicant / more co-applicant income),
                      Credit_History (repair credit - hardest, so it costs the most effort).
NOT changed: Gender, Married, Education, Property_Area, Dependents, ... (not actionable / not fair).

This is a small, transparent version of the idea behind libraries such as DiCE, so you can
explain every line in your viva. (You can cross-check it with `dice-ml` later.)
"""
import itertools

import numpy as np
import pandas as pd

TERM_OPTIONS = [120, 180, 240, 300, 360, 480]           # months
CO_INCOME_STEPS = [0, 500, 1000, 2000, 3000, 5000]      # extra co-applicant income (same unit as data)
LOAN_FRACTIONS = np.round(np.arange(1.0, 0.44, -0.05), 2)   # ask for 100 % ... 45 % of the loan

# Effort weights - assumptions you can tune and justify in the report
W_LOAN, W_TERM, W_CO, W_CREDIT = 1.0, 0.5, 1.0, 1.5


def _grid(base: pd.DataFrame, allow_credit_change: bool) -> pd.DataFrame:
    row = base.iloc[0]
    loan = row["LoanAmount"]
    loans = [loan] if pd.isna(loan) else sorted({float(round(loan * f)) for f in LOAN_FRACTIONS} | {float(loan)})
    term0 = row["Loan_Amount_Term"]
    terms = sorted(set(TERM_OPTIONS) | ({float(term0)} if not pd.isna(term0) else set()))
    cos = [row["CoapplicantIncome"] + s for s in CO_INCOME_STEPS]
    credit0 = row["Credit_History"]
    credits = [credit0]
    if allow_credit_change and credit0 != 1.0:
        credits.append(1.0)

    combos = list(itertools.product(loans, terms, cos, credits))
    grid = base.loc[base.index.repeat(len(combos))].reset_index(drop=True)   # keeps column dtypes
    for j, col in enumerate(["LoanAmount", "Loan_Amount_Term", "CoapplicantIncome", "Credit_History"]):
        grid[col] = [c[j] for c in combos]
    return grid


def _effort(row: pd.Series, new: pd.Series) -> float:
    e = 0.0
    if not pd.isna(row["LoanAmount"]):
        e += W_LOAN * abs(new["LoanAmount"] - row["LoanAmount"]) / max(row["LoanAmount"], 1)
    if not pd.isna(row["Loan_Amount_Term"]):
        e += W_TERM * abs(new["Loan_Amount_Term"] - row["Loan_Amount_Term"]) / max(row["Loan_Amount_Term"], 1)
    e += W_CO * (new["CoapplicantIncome"] - row["CoapplicantIncome"]) / max(row["ApplicantIncome"], 1)
    if _changed(new["Credit_History"], row["Credit_History"]):
        e += W_CREDIT
    return e


def _changed(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return False
    return bool(pd.isna(a) or pd.isna(b) or a != b)


def _describe(row: pd.Series, new: pd.Series) -> dict:
    out = {}
    if _changed(new["LoanAmount"], row["LoanAmount"]):
        out["LoanAmount"] = f"Reduce loan amount from {row['LoanAmount']:.0f} to {new['LoanAmount']:.0f} (thousands)"
    if _changed(new["Loan_Amount_Term"], row["Loan_Amount_Term"]):
        out["Loan_Amount_Term"] = (f"Set loan term to {new['Loan_Amount_Term']:.0f} months" if pd.isna(row["Loan_Amount_Term"])
                                   else f"Change loan term from {row['Loan_Amount_Term']:.0f} to {new['Loan_Amount_Term']:.0f} months")
    if _changed(new["CoapplicantIncome"], row["CoapplicantIncome"]):
        out["CoapplicantIncome"] = f"Add co-applicant income of {new['CoapplicantIncome'] - row['CoapplicantIncome']:.0f}"
    if _changed(new["Credit_History"], row["Credit_History"]):
        out["Credit_History"] = "Establish a good credit history (Credit_History = 1)"
    return out


def suggest(pipe, threshold: float, applicant, top_k: int = 3, allow_credit_change: bool = True):
    """Return up to top_k different ways for `applicant` (one raw row) to reach P(approve) >= threshold.
    Empty list = no combination of the allowed changes is enough."""
    base = applicant.to_frame().T.infer_objects() if isinstance(applicant, pd.Series) else applicant.iloc[[0]]
    row = base.iloc[0]
    grid = _grid(base, allow_credit_change)
    proba = pipe.predict_proba(grid)[:, 1]
    ok = np.where(proba >= threshold)[0]

    cands = []
    for i in ok:
        new = grid.iloc[i]
        changes = _describe(row, new)
        if changes:                                        # skip the "no change" row
            cands.append({"effort": _effort(row, new), "new_probability": float(proba[i]),
                          "changes": list(changes.values()), "key": tuple(sorted(changes))})
    cands.sort(key=lambda d: d["effort"])

    picked, seen = [], set()
    for c in cands:                                        # keep only the cheapest option per "type" of change
        if c["key"] not in seen:
            seen.add(c["key"])
            picked.append({k: c[k] for k in ("changes", "new_probability", "effort")})
        if len(picked) == top_k:
            break
    return picked
