"""Expense category classification using Multinomial Naive Bayes.

Trains a scikit-learn Pipeline combining TF-IDF text features, one-hot encoded
payment method, and non-negative scaled numeric columns with `MultinomialNB`,
saves the fitted model to `category_classifier.joblib`, and writes metrics to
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder


# Resolve F:\FAKHIR\Projects\Spending_Tracker from back_end\src\back_end\models.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = PROJECT_ROOT / "back_end"
DEFAULT_CLEAN_CSV_PATH = BACKEND_ROOT / "data" / "processed" / "expenses_clean.csv"
DEFAULT_ARTIFACTS_DIR = BACKEND_ROOT / "artifacts"
DEFAULT_MODEL_PATH = DEFAULT_ARTIFACTS_DIR / "category_classifier.joblib"
DEFAULT_REPORT_PATH = DEFAULT_ARTIFACTS_DIR / "model_metrics_report.json"

TEXT_COL = "combined_text"
CAT_COLS = ["payment_method"]
NUM_COLS = ["amount", "customer_monthly_income"]
TARGET_COL = "category"


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build non-negative feature columns required by `MultinomialNB`.

    Args:
        df: Cleaned expenses DataFrame.

    Returns:
        Feature DataFrame with text, categorical, and non-negative numeric columns.
    """
    work = df.copy()

    merchant = (
        work.get("merchant_name", pd.Series("unknown", index=work.index))
        .fillna("unknown")
        .astype(str)
    )
    item = (
        work.get("item_description", pd.Series("unknown", index=work.index))
        .fillna("unknown")
        .astype(str)
    )
    work[TEXT_COL] = (merchant + " " + item).str.strip()

    for col in CAT_COLS:
        if col not in work.columns:
            work[col] = "unknown"
        work[col] = work[col].fillna("unknown").astype(str)

    for col in NUM_COLS:
        if col not in work.columns:
            work[col] = 0.0
        # MultinomialNB requires non-negative inputs; clamp missing or negative values to 0.0.
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0).clip(lower=0.0)

    return work[[TEXT_COL, *CAT_COLS, *NUM_COLS]]


def build_multinomial_nb_pipeline(alpha: float = 0.5) -> Pipeline:
    """Create a preprocessing + `MultinomialNB` pipeline.

    Args:
        alpha: Laplace/Lidstone smoothing parameter for `MultinomialNB`.

    Returns:
        Unfitted scikit-learn `Pipeline`.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(lowercase=True, ngram_range=(1, 2)), TEXT_COL),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", MaxAbsScaler(), NUM_COLS),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", MultinomialNB(alpha=alpha)),
        ]
    )


def train_multinomial_nb(
    csv_path: str | Path = DEFAULT_CLEAN_CSV_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    alpha: float = 0.5,
    test_size: float = 0.2,
) -> dict[str, Any]:
    """Train `MultinomialNB`, save the `.joblib` model, and write a JSON report.

    Args:
        csv_path: Path to `expenses_clean.csv`.
        model_path: Output path for the saved classifier.
        report_path: Output path for the evaluation JSON report.
        alpha: Smoothing parameter passed to `MultinomialNB`.
        test_size: Holdout fraction used for evaluation.

    Returns:
        Summary dictionary including metrics and saved artifact paths.
    """
    src_path = Path(csv_path)
    out_model = Path(model_path)
    out_report = Path(report_path)

    if not src_path.exists():
        raise FileNotFoundError(f"Cleaned expenses CSV not found: {src_path}")

    df = pd.read_csv(src_path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Missing target column '{TARGET_COL}' in {src_path}")

    df = df.dropna(subset=[TARGET_COL]).copy()
    df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip().str.lower()
    df = df[df[TARGET_COL] != ""]

    if len(df) < 5 or df[TARGET_COL].nunique() < 2:
        raise ValueError("Need at least 5 labeled rows and 2 categories to train.")

    X = _prepare_features(df)
    y = df[TARGET_COL]

    class_counts = y.value_counts()
    can_stratify = bool(class_counts.min() >= 2 and len(df) * test_size >= y.nunique())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y if can_stratify else None,
    )

    pipeline = build_multinomial_nb_pipeline(alpha=alpha)
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    acc = float(accuracy_score(y_test, preds))
    macro_f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
    report_dict = classification_report(y_test, preds, output_dict=True, zero_division=0)

    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_model)

    summary: dict[str, Any] = {
        "model": "multinomial_naive_bayes",
        "alpha": alpha,
        "dataset": str(src_path),
        "total_rows_used": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "categories": sorted(y.unique().tolist()),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "model_path": str(out_model),
        "report_path": str(out_report),
        "classification_report": report_dict,
    }
    out_report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def predict_expense_category(
    record: dict[str, Any],
    model_path: str | Path = DEFAULT_MODEL_PATH,
    classifier: Any | None = None,
) -> str:
    """Predict a category for a single expense dictionary using `MultinomialNB`.

    Args:
        record: Expense dictionary with merchant, item, payment, or amount fields.
        model_path: Path to saved `.joblib` model if `classifier` is not supplied.
        classifier: Optional pre-loaded model pipeline.

    Returns:
        Predicted category string.
    """
    model = classifier
    if model is None:
        path = Path(model_path)
        if not path.exists():
            return "miscellaneous"
        model = joblib.load(path)

    features = _prepare_features(pd.DataFrame([record]))
    return str(model.predict(features)[0]).strip().lower()


if __name__ == "__main__":
    result = train_multinomial_nb()
    print(f"Model      : {result['model']}")
    print(f"Accuracy   : {result['accuracy']}")
    print(f"Macro F1   : {result['macro_f1']}")
    print(f"Saved model: {result['model_path']}")
    print(f"Saved JSON : {result['report_path']}")