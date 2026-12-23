"""
Streamlit app for the Smart Loan Approval Prediction System.
Run from the project root:   streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.append(str(Path(r"C:\Users\Shrawani Arun Jadhav\Downloads\loan-approval-prediction\models").resolve().parents[1] / "src"))
import counterfactual as cf  # noqa: E402

ROOT = Path(r"C:\Users\Shrawani Arun Jadhav\Downloads\loan-approval-prediction\models").resolve().parents[1]
MODEL_PATH = ROOT / "models" / "loan_model.joblib"
META_PATH = ROOT / "models" / "meta.json"

st.set_page_config(page_title="Smart Loan Approval", page_icon="🏦", layout="centered")


@st.cache_resource
def load_model():
    pipe = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text())
    return pipe, meta


if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python src/step2_train.py` first.")
    st.stop()

pipe, meta = load_model()

st.title("🏦 Smart Loan Approval Prediction")
st.caption(f"Model: {meta['model']}  |  Decision threshold: {meta['threshold']}  "
          f"(chosen to minimise business cost, not just to maximise accuracy)")

with st.form("applicant_form"):
    st.subheader("Applicant details")
    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self employed", ["No", "Yes"])
        property_area = st.selectbox("Property area", ["Urban", "Semiurban", "Rural"])
    with c2:
        applicant_income = st.number_input("Applicant income (monthly)", min_value=0, value=4000, step=100)
        coapplicant_income = st.number_input("Co-applicant income (monthly)", min_value=0, value=0, step=100)
        loan_amount = st.number_input("Loan amount (in thousands)", min_value=1, value=120, step=1)
        loan_term = st.selectbox("Loan term (months)", [120, 180, 240, 300, 360, 480], index=4)
        credit_history = st.selectbox("Credit history",
                                      ["Good (1)", "Bad (0)", "Unknown"])
    submitted = st.form_submit_button("Check eligibility", use_container_width=True)

st.caption("Gender and Married are collected for the fairness audit shown in the report; "
          "the deployed model does not use them to decide.")

if submitted:
    credit_map = {"Good (1)": 1.0, "Bad (0)": 0.0, "Unknown": None}
    row = pd.DataFrame([{
        "Gender": gender, "Married": married, "Dependents": dependents,
        "Education": education, "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income, "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount, "Loan_Amount_Term": float(loan_term),
        "Credit_History": credit_map[credit_history], "Property_Area": property_area,
    }])

    proba = float(pipe.predict_proba(row)[:, 1][0])
    approved = proba >= meta["threshold"]

    st.divider()
    if approved:
        st.success(f"### ✅ Likely to be APPROVED — P(approve) = {proba:.0%}")
    else:
        st.error(f"### ❌ Likely to be REJECTED — P(approve) = {proba:.0%}")
    st.progress(min(max(proba, 0.0), 1.0))
    st.caption("This is a decision-support estimate from a model trained on historical data, "
              "not an automatic or final decision.")

    if not approved:
        st.subheader("What could change this outcome?")
        suggestions = cf.suggest(pipe, meta["threshold"], row, top_k=3)
        if not suggestions:
            st.write("No combination of the adjustable factors (loan amount, term, "
                    "co-applicant income, credit history) reaches approval on their own.")
        else:
            for s in suggestions:
                with st.container(border=True):
                    for c in s["changes"]:
                        st.write(f"- {c}")
                    st.caption(f"Estimated new approval probability: {s['new_probability']:.0%}")
        st.caption("Recourse suggestions only vary factors an applicant can act on — "
                  "never gender, marital status, education or dependents.")

st.divider()
with st.expander("About this project"):
    st.write(
        "This app is part of a final-year project: a loan approval model that reports "
        "its accuracy against naive baselines, explains individual decisions, is audited "
        "for fairness across gender and marital status, and suggests realistic changes "
        "to a rejected applicant. See the `reports/` folder for the full analysis."
    )
