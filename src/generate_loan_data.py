"""Generate realistic banking loan repayment dataset aligned with SecureLend features."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_loan_dataset(output_path: Path, n_rows: int = 2000, seed: int = 77) -> Path:
    rng = np.random.default_rng(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    loan_amnt = np.round(rng.uniform(2500, 35000, size=n_rows), -2)
    term_months = rng.choice([36, 60], size=n_rows, p=[0.72, 0.28])
    int_rate = np.round(np.clip(rng.normal(13.2, 4.1, size=n_rows), 5.5, 28.5), 2)
    annual_inc = np.round(np.clip(rng.lognormal(mean=11.0, sigma=0.52, size=n_rows), 20000, 250000), 0)
    dti = np.round(np.clip(rng.normal(18.5, 8.0, size=n_rows), 1.0, 42.0), 2)
    fico_score = np.clip(rng.normal(695, 42, size=n_rows).astype(int), 560, 840)
    emp_length_yrs = rng.integers(0, 11, size=n_rows)
    home_ownership = rng.choice(["RENT", "MORTGAGE", "OWN"], size=n_rows, p=[0.44, 0.44, 0.12])
    purpose = rng.choice(
        ["debt_consolidation", "credit_card", "home_improvement", "small_business", "major_purchase"],
        size=n_rows,
        p=[0.45, 0.22, 0.14, 0.10, 0.09],
    )
    delinq_2yrs = rng.poisson(lam=0.35, size=n_rows)
    revol_util = np.round(np.clip(rng.normal(52.0, 22.0, size=n_rows), 2.0, 99.0), 1)
    total_acc = rng.integers(3, 45, size=n_rows)

    logit = (
        0.11 * (int_rate - 13.0)
        + 0.045 * (dti - 18.0)
        - 0.015 * (fico_score - 690)
        + 0.35 * delinq_2yrs
        + 0.015 * (revol_util - 50.0)
        + np.where(term_months == 60, 0.45, 0.0)
        + np.where(purpose == "small_business", 0.40, 0.0)
        - 0.000012 * (annual_inc - 65000)
        + rng.normal(0, 0.45, size=n_rows)
        - 1.35
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    defaulted = (rng.random(n_rows) < prob).astype(int)

    df = pd.DataFrame(
        {
            "loan_amnt": loan_amnt,
            "term_months": term_months,
            "int_rate": int_rate,
            "annual_inc": annual_inc,
            "dti": dti,
            "fico_score": fico_score,
            "emp_length_yrs": emp_length_yrs,
            "home_ownership": home_ownership,
            "purpose": purpose,
            "delinq_2yrs": delinq_2yrs,
            "revol_util": revol_util,
            "total_acc": total_acc,
            "defaulted": defaulted,
        }
    )
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "loan_repayment_data.csv"
    generate_loan_dataset(out)
    print(f"Generated loan dataset at {out}")
