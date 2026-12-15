"""Expense category classifier training, comparison, and report generation.

This module trains a category classifier on `expenses_clean.csv` using
Multinomial Naive Bayes (best suited for receipt/merchant text) alongside
Decision Tree and KNN baselines, saves the winning model to
`category_classifier.joblib`, and writes an evaluation report to
`model_metrics_report.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


# Resolve F:\FAKHIR\Projects\Spending_Tracker from back_end\src\back_end\category_classifier.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = PROJECT_ROOT / "back_end"
DEFAULT_CLEAN_CSV_PATH = BACKEND_ROOT / "data" / "processed" / "expenses_clean.csv"
DEFAULT_ARTIFACTS_DIR = BACKEND_ROOT / "artifacts"
DEFAULT_MODEL_PATH = DEFAULT_ARTIFACTS_DIR / "category_classifier.joblib"
DEFAULT_REPORT_PATH = DEFAULT_ARTIFACTS_DIR / "model_metrics_report.json"

TEXT_FEATURE_COL = "combined_text"
CATEGORICAL_COLS = ["payment_method"]
NUMERIC_COLS = ["amount", "customer_monthly_income"]
TARGET_COL = "category"


def _build_feature_df(df: pd.DataFrame) -> pd.DataFrame:
    """Combine text fields into a single string and prepare numeric/categorical columns.

    Args:
        df: Cleaned expenses DataFrame.

    Returns:
        DataFrame containing feature columns ready for preprocessing.
    """
    work = df.copy()

    # Combine merchant and item details into one text column for TF-IDF vectorization.
    merchant = work.get("merchant_name", pd.Series("unknown", index=work.index)).fillna("unknown").astype(str)
    item = work.get("item_description", pd.Series("unknown", index=work.index)).fillna("unknown").astype(str)
    work[TEXT_FEATURE_COL] = (merchant + " " + item).str.strip()

    for col in CATEGORICAL_COLS:
        if col not in work.columns:
            work[col] = "unknown"
        work[col] = work[col].fillna("unknown").astype(str)

    for col in NUMERIC_COLS:
        if col not in work.columns:
            work[col] = 0.0
        # MultinomialNB requires non-negative values; clip negatives to 0.0.
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0).clip(lower=0.0)

    return work[[TEXT_FEATURE_COL, *CATEGORICAL_COLS, *NUMERIC_COLS]]


def _make_preprocessor() -> ColumnTransformer:
    """Build feature transformers for text, categorical, and numeric columns.

    Returns:
        Configured `ColumnTransformer`.
    """
    return ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(lowercase=True, ngram_range=(1, 2)), TEXT_FEATURE_COL),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
            ("num", MaxAbsScaler(), NUMERIC_COLS),
        ],
        remainder="drop",
    )


def _candidate_pipelines() -> dict[str, Pipeline]:
    """Create pipelines for Naive Bayes (primary), Decision Tree, and KNN.

    Returns:
        Mapping of model name to scikit-learn `Pipeline`.
    """
    return {
        "multinomial_naive_bayes": Pipeline(
            steps=[
                ("prep", _make_preprocessor()),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                ("prep", _make_preprocessor()),
                ("clf", DecisionTreeClassifier(max_depth=12, min_samples_leaf=2, random_state=42)),
            ]
        ),
        "knn": Pipeline(
            steps=[
                ("prep", _make_preprocessor()),
                ("clf", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
    }


def train_and_evaluate_classifier(
    csv_path: str | Path = DEFAULT_CLEAN_CSV_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    test_size: float = 0.2,
) -> dict[str, Any]:
    """Train candidate classifiers, save the best model, and write a JSON report.

    Args:
        csv_path: Path to `expenses_clean.csv`.
        model_path: Destination path for the saved `.joblib` classifier.
        report_path: Destination path for the JSON evaluation report.
        test_size: Fraction of rows held out for testing.

    Returns:
        Dictionary containing the evaluation summary and saved file paths.
    """
    src_path = Path(csv_path)
    out_model = Path(model_path)
    out_report = Path(report_path)

    if not src_path.exists():
        raise FileNotFoundError(f"Cleaned expenses CSV not found: {src_path}")

    df = pd.read_csv(src_path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Missing required target column '{TARGET_COL}' in {src_path}")

    # Keep only rows with a valid category label.
    df = df.dropna(subset=[TARGET_COL]).copy()
    df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip().str.lower()
    df = df[df[TARGET_COL] != ""]

    if len(df) < 5 or df[TARGET_COL].nunique() < 2:
        raise ValueError("Need at least 5 labeled rows and 2 categories to train a classifier.")

    X = _build_feature_df(df)
    y = df[TARGET_COL]

    # Stratify only when every class has at least 2 samples and split allows it.
    class_counts = y.value_counts()
    can_stratify = bool(class_counts.min() >= 2 and len(df) * test_size >= y.nunique())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y if can_stratify else None,
    )

    pipelines = _candidate_pipelines()
    results: dict[str, dict[str, Any]] = {}
    trained_models: dict[str, Pipeline] = {}

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        acc = float(accuracy_score(y_test, preds))
        macro_f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
        report_dict = classification_report(y_test, preds, output_dict=True, zero_division=0)

        results[name] = {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "classification_report": report_dict,
        }
        trained_models[name] = pipe

    # Pick the model with the highest macro F1 (breaking ties toward Naive Bayes).
    best_model_name = max(
        results.keys(),
        key=lambda k: (
            results[k]["macro_f1"],
            results[k]["accuracy"],
            1 if k == "multinomial_naive_bayes" else 0,
        ),
    )
    best_pipeline = trained_models[best_model_name]

    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_report.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, out_model)

    report_payload: dict[str, Any] = {
        "dataset": str(src_path),
        "total_rows_used": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "categories": sorted(y.unique().tolist()),
        "best_model": best_model_name,
        "model_path": str(out_model),
        "models": results,
    }

    out_report.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    report_payload["report_path"] = str(out_report)
    return report_payload


def predict_category(
    record: dict[str, Any],
    model_path: str | Path = DEFAULT_MODEL_PATH,
    classifier: Any | None = None,
) -> str:
    """Predict a single expense category using the saved or provided classifier.

    Args:
        record: Dictionary containing fields like `merchant_name`, `item_description`,
            `payment_method`, `amount`, and `customer_monthly_income`.
        model_path: Path to `category_classifier.joblib` if `classifier` is not passed.
        classifier: Optional already-loaded model pipeline.

    Returns:
        Predicted category string.
    """
    model = classifier
    if model is None:
        path = Path(model_path)
        if not path.exists():
            return "miscellaneous"
        model = joblib.load(path)

    row_df = pd.DataFrame([record])
    features = _build_feature_df(row_df)
    prediction = model.predict(features)[0]
    return str(prediction).strip().lower()


if __name__ == "__main__":
    summary = train_and_evaluate_classifier()
    print(f"Best model : {summary['best_model']}")
    print(f"Saved model: {summary['model_path']}")
    print(f"Saved report: {summary['report_path']}")
    for model_name, metrics in summary["models"].items():
        print(f"  - {model_name}: accuracy={metrics['accuracy']}, macro_f1={metrics['macro_f1']}")