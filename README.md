# SecureLend — Loan Defaulter Prediction & Interactive Risk Dashboard

An end-to-end banking credit-risk machine learning project that predicts whether a loan applicant will repay or default, compares multiple ensemble models, and provides an interactive Streamlit dashboard plus a standalone HTML analytics report.

> Includes the original exploratory Colab notebooks (`copy_of_loan_defaulter__1.ipynb`) alongside a reproducible Python training pipeline, serialized model artifact, interactive dashboard, and automated tests.

## Quickstart & How to View Outputs
```bash
pip install -r requirements.txt
python src/generate_loan_data.py
python src/train_loan_model.py
pytest
streamlit run dashboard.py
```
- **Static HTML Output:** Open `reports/securelend_dashboard.html` in any browser.
- **Interactive Dashboard:** Run `streamlit run dashboard.py` to explore model benchmarks, feature drivers, and live borrower risk scoring.
