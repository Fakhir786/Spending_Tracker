from datetime import datetime, timezone
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# Resolve F:\FAKHIR\Projects\Spending_Tracker from back_end\src\back_end\models.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = PROJECT_ROOT / "back_end"
PROCESSED_DATA_DIR = BACKEND_ROOT / "data" / "processed"
ARTIFACTS_DIR = BACKEND_ROOT / "artifacts"

DEFAULT_CLEAN_EXPENSES_PATH = PROCESSED_DATA_DIR / "expenses_clean.csv"
DEFAULT_CLASSIFIER_PATH = ARTIFACTS_DIR / "category_classifier.joblib"
DEFAULT_METRICS_REPORT_PATH = ARTIFACTS_DIR / "model_metrics_report.json"


def _build_text_feature(df: pd.DataFrame) -> pd.Series:
    """Combine available text columns into a single string feature for classification.

    Reads text fields such as merchant name, description, notes, and payment
    method, trims outer whitespace, lowercases text, and joins them with spaces
    using plain string operations.

    Args:
        df: Expense DataFrame that may contain text columns.

    Returns:
        A pandas Series of clean text strings aligned with `df.index`.
    """
    candidate_cols = ["merchant_name", "description", "notes", "payment_method"]
    present_cols = [col for col in candidate_cols if col in df.columns]

    if not present_cols:
        return pd.Series([""] * len(df), index=df.index, dtype="object")

    combined_text = pd.Series([""] * len(df), index=df.index, dtype="object")
    for col in present_cols:
        part = df[col].fillna("").astype(str).str.strip().str.lower()
        combined_text = (combined_text + " " + part).str.strip()

    return combined_text


def _prepare_classification_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build a clean feature DataFrame (`text_input` and `amount`) for the tree model.

    Prepares text features from available text columns and converts `amount` to
    numeric values, filling missing amounts with the column median so training,
    tuning, and testing use the exact same input layout.

    Args:
        df: Expense DataFrame with text and/or numeric amount columns.

    Returns:
        DataFrame containing ['text_input', 'amount'] ready for the pipeline.
    """
    features = pd.DataFrame(index=df.index)
    features["text_input"] = _build_text_feature(df)

    if "amount" in df.columns:
        amounts = pd.to_numeric(df["amount"], errors="coerce")
        median_amount = float(amounts.median()) if amounts.notna().any() else 0.0
        features["amount"] = amounts.fillna(median_amount)
    else:
        features["amount"] = 0.0

    return features


def _build_classifier_pipeline(
    max_depth: int | None,
    min_samples_leaf: int,
    random_state: int = 42,
) -> Pipeline:
    """Create a scikit-learn pipeline with TF-IDF text, scaled amount, and DecisionTreeClassifier.

    Args:
        max_depth: Maximum depth of the decision tree (None allows full depth).
        min_samples_leaf: Minimum samples required at each leaf node.
        random_state: Seed for reproducible tree behavior.

    Returns:
        An unfitted scikit-learn `Pipeline`.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(lowercase=True, ngram_range=(1, 2)), "text_input"),
            ("num", StandardScaler(), ["amount"]),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=random_state,
                ),
            ),
        ]
    )


def _compute_classification_metrics(
    y_true: pd.Series, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute weighted F1, accuracy, precision, and recall for category predictions.

    Weighted F1 is chosen as the main hyperparameter selection metric because
    personal spending categories are typically imbalanced across classes.

    Args:
        y_true: Ground-truth category labels.
        y_pred: Predicted category labels from the model.

    Returns:
        Dictionary of rounded evaluation metrics.
    """
    return {
        "f1_weighted": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_weighted": round(
            float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "recall_weighted": round(
            float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
    }


def train_and_tune_category_classifier(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size_from_train: float = 0.2,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, object]]:
    """Train, tune hyperparameters, and evaluate a DecisionTreeClassifier pipeline.

    Splits data into a final test holdout set and a training/validation portion,
    evaluates candidate `max_depth` and `min_samples_leaf` values using
    `f1_weighted` on validation data, and then evaluates the best model on the
    unseen test split.

    Args:
        df: Labeled expense DataFrame containing 'category' and feature columns.
        test_size: Fraction of full dataset reserved for final testing.
        val_size_from_train: Fraction of training rows held out for tuning selection.
        random_state: Seed for reproducible dataset splits and tree training.

    Returns:
        A tuple of `(best_pipeline, stage_report)` containing the best fitted
        pipeline and a dictionary with 'train', 'tuning', and 'test' metrics.
    """
    if df.empty or "category" not in df.columns:
        raise ValueError("DataFrame must be non-empty and include a 'category' column.")

    work = df.copy()
    work["category"] = work["category"].fillna("").astype(str).str.strip()
    work = work[work["category"] != ""].reset_index(drop=True)

    unique_classes = work["category"].nunique()
    if len(work) < 15 or unique_classes < 2:
        raise ValueError(
            "Need at least 15 labeled rows across at least 2 categories for train/tune/test."
        )

    X = _prepare_classification_features(work)
    y = work["category"]

    class_counts = y.value_counts()
    can_stratify_full = (
        bool((class_counts >= 2).all()) and len(work) * test_size >= unique_classes
    )

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if can_stratify_full else None,
    )

    train_full_counts = y_train_full.value_counts()
    can_stratify_val = (
        bool((train_full_counts >= 2).all())
        and len(X_train_full) * val_size_from_train >= unique_classes
    )

    X_sub_train, X_val, y_sub_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_size_from_train,
        random_state=random_state,
        stratify=y_train_full if can_stratify_val else None,
    )

    baseline_model = _build_classifier_pipeline(
        max_depth=None, min_samples_leaf=1, random_state=random_state
    )
    baseline_model.fit(X_sub_train, y_sub_train)
    train_metrics = _compute_classification_metrics(
        y_sub_train, baseline_model.predict(X_sub_train)
    )
    val_baseline_metrics = _compute_classification_metrics(
        y_val, baseline_model.predict(X_val)
    )

    candidate_params: list[tuple[int | None, int]] = [
        (8, 2),
        (12, 3),
        (16, 3),
        (20, 5),
        (None, 2),
    ]

    tuning_trials: list[dict[str, object]] = []
    best_params: dict[str, int | None] = {"max_depth": None, "min_samples_leaf": 1}
    best_val_f1 = -1.0

    for max_depth, min_samples_leaf in candidate_params:
        trial_model = _build_classifier_pipeline(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        trial_model.fit(X_sub_train, y_sub_train)
        val_preds = trial_model.predict(X_val)
        trial_scores = _compute_classification_metrics(y_val, val_preds)

        tuning_trials.append(
            {
                "max_depth": max_depth,
                "min_samples_leaf": min_samples_leaf,
                "val_f1_weighted": trial_scores["f1_weighted"],
                "val_accuracy": trial_scores["accuracy"],
            }
        )

        if trial_scores["f1_weighted"] > best_val_f1:
            best_val_f1 = trial_scores["f1_weighted"]
            best_params = {
                "max_depth": max_depth,
                "min_samples_leaf": min_samples_leaf,
            }

    best_model = _build_classifier_pipeline(
        max_depth=best_params["max_depth"],
        min_samples_leaf=int(best_params["min_samples_leaf"] or 1),
        random_state=random_state,
    )
    best_model.fit(X_train_full, y_train_full)
    test_preds = best_model.predict(X_test)
    test_metrics = _compute_classification_metrics(y_test, test_preds)

    report: dict[str, object] = {
        "model_type": "DecisionTreeClassifier",
        "primary_tuning_metric": "f1_weighted",
        "dataset_splits": {
            "sub_train_rows": int(len(X_sub_train)),
            "val_rows": int(len(X_val)),
            "train_full_rows": int(len(X_train_full)),
            "test_rows": int(len(X_test)),
            "num_categories": int(unique_classes),
        },
        "train_metrics": train_metrics,
        "tuning": {
            "baseline_val_metrics": val_baseline_metrics,
            "best_params": best_params,
            "best_val_f1_weighted": best_val_f1,
            "trials": tuning_trials,
        },
        "test_metrics": test_metrics,
    }
    return best_model, report


def save_model_artifact(
    model: object, artifact_path: Path = DEFAULT_CLASSIFIER_PATH
) -> Path:
    """Save a trained model or pipeline to disk using joblib.

    Args:
        model: Fitted scikit-learn Pipeline or estimator to save.
        artifact_path: Target path for the `.joblib` artifact file.

    Returns:
        The `Path` where the model artifact was saved.
    """
    target_path = Path(artifact_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target_path)
    return target_path


def load_model_artifact(artifact_path: Path = DEFAULT_CLASSIFIER_PATH) -> object:
    """Load a saved model artifact from disk using joblib.

    Args:
        artifact_path: Path to the saved `.joblib` artifact file.

    Returns:
        The loaded model or pipeline object.
    """
    target_path = Path(artifact_path)
    if not target_path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {target_path}")

    return joblib.load(target_path)


def predict_categories(model: Pipeline, df: pd.DataFrame) -> pd.Series:
    """Predict expense categories for new transactions using a trained classifier.

    Args:
        model: Fitted classification `Pipeline`.
        df: DataFrame of transactions to classify.

    Returns:
        A pandas Series of predicted category names.
    """
    if df.empty:
        return pd.Series([], index=df.index, dtype="object")

    X = _prepare_classification_features(df)
    preds = model.predict(X)
    return pd.Series(preds, index=df.index, name="predicted_category")


def save_metrics_report(
    report_data: dict[str, object],
    report_path: Path = DEFAULT_METRICS_REPORT_PATH,
) -> Path:
    """Save training, tuning, and testing model metrics to a JSON report file.

    Args:
        report_data: Dictionary containing model training, tuning, and test metrics.
        report_path: Destination file path for the saved JSON report.

    Returns:
        The `Path` where the metrics report was saved.
    """
    target_path = Path(report_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    with target_path.open("w", encoding="utf-8") as file_obj:
        json.dump(report_data, file_obj, indent=2)

    return target_path


def run_models_pipeline(
    clean_path: Path = DEFAULT_CLEAN_EXPENSES_PATH,
    artifact_path: Path = DEFAULT_CLASSIFIER_PATH,
    report_path: Path = DEFAULT_METRICS_REPORT_PATH,
) -> dict[str, object]:
    """Run training, tuning, testing, artifact saving, and metrics report export.

    Args:
        clean_path: Path to the cleaned expenses CSV file.
        artifact_path: Destination path for saving the best classifier `.joblib`.
        report_path: Destination path for saving the JSON metrics report.

    Returns:
        The complete report dictionary written to disk.
    """
    full_report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": str(clean_path),
    }

    if not clean_path.exists():
        print(f"Cleaned data not found at {clean_path}; skipping model training.")
        full_report["status"] = "skipped_missing_data"
        save_metrics_report(full_report, report_path)
        return full_report

    df = pd.read_csv(clean_path)
    full_report["rows_loaded"] = int(len(df))

    try:
        best_classifier, clf_report = train_and_tune_category_classifier(df)
        saved_artifact = save_model_artifact(best_classifier, artifact_path)
        clf_report["artifact_path"] = str(saved_artifact)
        full_report["classifier"] = clf_report
    except ValueError as exc:
        full_report["classifier_error"] = str(exc)

    saved_report = save_metrics_report(full_report, report_path)
    full_report["report_path"] = str(saved_report)
    return full_report


if __name__ == "__main__":
    summary = run_models_pipeline()
    print("Saved model metrics report to:", summary.get("report_path"))
    if "classifier" in summary:
        clf = summary["classifier"]
        print("Classifier tuning best params:", clf["tuning"]["best_params"])
        print("Classifier test metrics:", clf["test_metrics"])