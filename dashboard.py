"""Interactive Streamlit dashboard for SecureLend Loan Default Risk Assessment."""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
BUNDLE = joblib.load(ROOT / "artifacts" / "securelend_model.joblib")
MODEL = BUNDLE["model"]
SUMMARY = BUNDLE["summary"]

st.set_page_config(page_title="SecureLend Risk Dashboard", layout="wide")
st.title("SecureLend — Loan Defaulter Prediction Dashboard")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Dataset Loans", SUMMARY["rows"])
c2.metric("Default Rate", f"{SUMMARY['default_rate']*100:.1f}%")
c3.metric("Best Model", SUMMARY["best_model"])
c4.metric("Best ROC-AUC", SUMMARY["best_metrics"]["roc_auc"])

st.subheader("Model Benchmark Comparison")
st.dataframe(pd.DataFrame(SUMMARY["comparison"]).T, use_container_width=True)

diag_img = ROOT / "reports" / "securelend_diagnostics.png"
if diag_img.exists():
    st.image(str(diag_img), caption="ROC Curve & Confusion Matrix", use_container_width=True)

st.subheader("Live Borrower Default Risk Simulator")
col1, col2, col3 = st.columns(3)
loan_amnt = col1.number_input("Loan Amount ($)", 1000, 50000, 14000, step=500)
term_months = col1.selectbox("Term (Months)", [36, 60])
int_rate = col1.slider("Interest Rate (%)", 5.0, 30.0, 14.5)
annual_inc = col2.number_input("Annual Income ($)", 15000, 300000, 62000, step=2000)
dti = col2.slider("Debt-to-Income Ratio (DTI)", 1.0, 45.0, 19.5)
fico_score = col2.slider("FICO Score", 550, 850, 685)
emp_length_yrs = col3.slider("Employment Length (Years)", 0, 10, 4)
home_ownership = col3.selectbox("Home Ownership", ["RENT", "MORTGAGE", "OWN"])
purpose = col3.selectbox("Loan Purpose", ["debt_consolidation", "credit_card", "home_improvement", "small_business", "major_purchase"])
delinq_2yrs = col1.number_input("Delinquencies (2 yrs)", 0, 10, 0)
revol_util = col2.slider("Revolving Utilization (%)", 0.0, 100.0, 52.0)
total_acc = col3.number_input("Total Credit Accounts", 1, 60, 14)

if st.button("Predict Default Risk", type="primary"):
    row = pd.DataFrame([{
        "loan_amnt": loan_amnt, "term_months": term_months, "int_rate": int_rate,
        "annual_inc": annual_inc, "dti": dti, "fico_score": fico_score,
        "emp_length_yrs": emp_length_yrs, "home_ownership": home_ownership,
        "purpose": purpose, "delinq_2yrs": delinq_2yrs, "revol_util": revol_util,
        "total_acc": total_acc,
    }])
    prob = float(MODEL.predict_proba(row)[0, 1])
    tier = "High Default Risk" if prob >= 0.55 else ("Moderate Watch" if prob >= 0.30 else "Low Risk (Approve)")
    st.metric("Predicted Default Probability", f"{prob*100:.2f}%", delta=tier)
