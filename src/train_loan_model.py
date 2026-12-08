"""Train and benchmark loan-default models, export diagnostics, and build standalone HTML dashboard."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLS = ["loan_amnt", "term_months", "int_rate", "annual_inc", "dti", "fico_score", "emp_length_yrs", "delinq_2yrs", "revol_util", "total_acc"]
CAT_COLS = ["home_ownership", "purpose"]


def _build_prep() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC_COLS),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT_COLS),
        ]
    )


def train_securelend(project_root: Path) -> dict:
    df = pd.read_csv(project_root / "data" / "loan_repayment_data.csv")
    X = df[NUMERIC_COLS + CAT_COLS]
    y = df["defaulted"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
        "AdaBoost": AdaBoostClassifier(n_estimators=150, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=160, learning_rate=0.05, random_state=42),
    }

    results = {}
    fitted = {}
    for name, clf in models.items():
        pipe = Pipeline([("prep", _build_prep()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        }
        fitted[name] = pipe

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_pipe = fitted[best_name]

    artifacts_dir = project_root / "artifacts"
    reports_dir = project_root / "reports"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=130)
    RocCurveDisplay.from_estimator(best_pipe, X_test, y_test, ax=axes[0], name=best_name)
    axes[0].set_title(f"ROC Curve ({best_name})")
    ConfusionMatrixDisplay.from_estimator(best_pipe, X_test, y_test, ax=axes[1], cmap="Blues")
    axes[1].set_title("Confusion Matrix")
    plt.tight_layout()
    diag_path = reports_dir / "securelend_diagnostics.png"
    fig.savefig(diag_path)
    plt.close(fig)

    summary = {
        "rows": int(len(df)),
        "default_rate": round(float(y.mean()), 4),
        "best_model": best_name,
        "best_metrics": results[best_name],
        "comparison": results,
    }
    joblib.dump({"model": best_pipe, "summary": summary}, artifacts_dir / "securelend_model.joblib")
    (reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    img_b64 = base64.b64encode(diag_path.read_bytes()).decode("ascii")
    rows_html = "".join(
        f"<tr><td><b>{m}</b></td><td>{v['accuracy']}</td><td>{v['precision']}</td><td>{v['recall']}</td><td>{v['f1']}</td><td>{v['roc_auc']}</td></tr>"
        for m, v in results.items()
    )
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>SecureLend — Loan Default Analytics</title>
<style>
body {{ font-family: Segoe UI, Arial, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:28px; }}
.wrap {{ max-width:960px; margin:0 auto; }}
.card {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:18px; margin-bottom:18px; }}
table {{ width:100%; border-collapse:collapse; }} th,td {{ padding:9px; border-bottom:1px solid #334155; text-align:left; }}
th {{ color:#38bdf8; }} img {{ width:100%; border-radius:8px; background:#fff; }}
</style></head><body><div class="wrap">
<h1 style="color:#38bdf8;">SecureLend — Loan Defaulter Prediction Dashboard</h1>
<p>Dataset: {summary['rows']} loans | Default Rate: {summary['default_rate']*100:.1f}% | Selected Model: <b>{best_name}</b> (ROC-AUC: {summary['best_metrics']['roc_auc']})</p>
<div class="card"><h3>Model Benchmark</h3><table><thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th></tr></thead><tbody>{rows_html}</tbody></table></div>
<div class="card"><img src="data:image/png;base64,{img_b64}" alt="Diagnostics"></div>
</div></body></html>"""
    (reports_dir / "securelend_dashboard.html").write_text(html, encoding="utf-8")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(train_securelend(root), indent=2))
