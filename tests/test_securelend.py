from pathlib import Path
import sys
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generate_loan_data import generate_loan_dataset
from train_loan_model import train_securelend


def test_securelend_pipeline():
    generate_loan_dataset(ROOT / "data" / "loan_repayment_data.csv", n_rows=2000, seed=77)
    summary = train_securelend(ROOT)
    assert summary["best_metrics"]["roc_auc"] >= 0.74
    assert (ROOT / "reports" / "securelend_dashboard.html").exists()

    bundle = joblib.load(ROOT / "artifacts" / "securelend_model.joblib")
    sample = pd.DataFrame([{
        "loan_amnt": 25000, "term_months": 60, "int_rate": 24.0, "annual_inc": 32000,
        "dti": 34.0, "fico_score": 590, "emp_length_yrs": 1, "home_ownership": "RENT",
        "purpose": "small_business", "delinq_2yrs": 2, "revol_util": 88.0, "total_acc": 8,
    }])
    prob = float(bundle["model"].predict_proba(sample)[0, 1])
    assert prob > 0.50
