from __future__ import annotations

from pathlib import Path
from typing import Any
import joblib
import pandas as pd


# Resolve F:\FAKHIR\Projects\Spending_Tracker from back_end\src\back_end\normalizer.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = PROJECT_ROOT / "back_end"
DEFAULT_CLASSIFIER_PATH = BACKEND_ROOT / "artifacts" / "category_classifier.joblib"

CATEGORY_FEATURE_COLS = [
    "amount",
    "customer_monthly_income",
    "day_of_week",
    "month",
    "currency",
    "payment_method",
    "text_blob",
]

CATEGORY_ALIASES = {
    "misc": "miscellaneous",
    "misc.": "miscellaneous",
    "miscellaneous": "miscellaneous",
    "other": "miscellaneous",
    "uncategorized": "miscellaneous",
    "health": "healthcare",
    "healthcare": "healthcare",
    "medical": "healthcare",
    "pharmacy": "healthcare",
    "healthcare & pharmacy": "healthcare",
    "grocery": "groceries",
    "groceries": "groceries",
    "food-groceries": "groceries",
    "food & groceries": "groceries",
    "utilities": "utilities_and_bills",
    "utility": "utilities_and_bills",
    "bills": "utilities_and_bills",
    "utilities & bills": "utilities_and_bills",
    "utilities_and_bills": "utilities_and_bills",
    "dining": "food_and_dining",
    "food": "food_and_dining",
    "food & drink": "food_and_dining",
    "cafe/dining": "food_and_dining",
    "dining & coffee": "food_and_dining",
    "food_and_dining": "food_and_dining",
    "transport": "transportation",
    "transportation": "transportation",
    "transport & fuel": "transportation",
    "fuel/transit": "transportation",
    "travel": "transportation",
    "shopping": "shopping",
    "shopping & apparel": "shopping",
    "apparel": "shopping",
    "clothing": "shopping",
    "entertainment": "entertainment",
    "entertainment & subscriptions": "entertainment",
    "subscriptions": "entertainment",
    "media": "entertainment",
}


def _clean_text_value(value: Any, default: str = "unknown", lowercase: bool = True) -> str:
    """Normalize a scalar value into a clean string without extra whitespace.

    Args:
        value: Raw scalar value from a receipt or form.
        default: Fallback string when value is missing or blank.
        lowercase: Whether to lowercase the resulting string.

    Returns:
        Cleaned string value.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default

    text = " ".join(str(value).strip().split())
    if text == "" or text.lower() in {"nan", "none", "null", "n/a", "nat"}:
        return default
    return text.lower() if lowercase else text


def _normalize_date_str(value: Any) -> str | None:
    """Parse a date value into `YYYY-MM-DD`, or return None if invalid.

    Args:
        value: Date string or date-like value.

    Returns:
        ISO date string (`YYYY-MM-DD`) or None.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "n/a", "nat"}:
        return None
    parsed = pd.to_datetime(text, format="mixed", errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")


def _normalize_number(value: Any) -> float | None:
    """Convert currency or numeric text into a float, or return None.

    Args:
        value: Numeric or currency-formatted string value.

    Returns:
        Parsed float or None.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "n/a", "err"}:
        return None

    # Handle accounting parentheses for negative numbers such as (120.50)
    is_negative = text.startswith("(") and text.endswith(")")
    cleaned_chars = [
        ch for ch in text if ch.isdigit() or ch in {".", "-"}
    ]
    numeric_str = "".join(cleaned_chars)
    if not numeric_str:
        return None

    try:
        num = float(numeric_str)
    except ValueError:
        return None
    return -abs(num) if is_negative else num


def _normalize_category(value: Any) -> str | None:
    """Map raw or aliased category text to a standard category name.

    Args:
        value: Raw category label.

    Returns:
        Standardized category string, or None when missing/unknown.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = " ".join(str(value).strip().lower().split())
    if text in {"", "nan", "none", "null", "n/a", "unknown"}:
        return None

    first_pass = CATEGORY_ALIASES.get(text, text.replace(" ", "_"))
    return CATEGORY_ALIASES.get(first_pass, first_pass)


def _build_classifier_features(record: dict[str, Any], tx_date: str | None, amount: float | None, currency: str, payment_method: str, merchant_name: str, item_description: str, monthly_income: float) -> pd.DataFrame:
    """Build the feature DataFrame expected by the saved category classifier.

    Args:
        record: Source record dictionary.
        tx_date: Normalized ISO date string or None.
        amount: Normalized numeric amount or None.
        currency: Uppercase currency code.
        payment_method: Normalized payment method.
        merchant_name: Normalized merchant name.
        item_description: Normalized item description.
        monthly_income: Customer monthly income float.

    Returns:
        Single-row DataFrame aligned with `CATEGORY_FEATURE_COLS`.
    """
    parsed_date = pd.to_datetime(tx_date or "2026-01-01", errors="coerce")
    day_of_week = int(parsed_date.dayofweek) if pd.notna(parsed_date) else 0
    month = int(parsed_date.month) if pd.notna(parsed_date) else 1
    text_blob = f"{merchant_name} {item_description}".strip()

    row = {
        "amount": float(amount) if amount is not None else 0.0,
        "customer_monthly_income": float(monthly_income),
        "day_of_week": day_of_week,
        "month": month,
        "currency": currency,
        "payment_method": payment_method,
        "text_blob": text_blob,
    }
    _ = record
    return pd.DataFrame([row], columns=CATEGORY_FEATURE_COLS)


def load_category_classifier(
    classifier_path: str | Path = DEFAULT_CLASSIFIER_PATH,
) -> Any | None:
    """Load the saved category classifier pipeline if it exists on disk.

    Args:
        classifier_path: Path to `.joblib` classifier file.

    Returns:
        Loaded estimator/pipeline or None if missing.
    """
    path = Path(classifier_path)
    if not path.exists():
        return None
    return joblib.load(path)


def normalize_expense_record(
    record: dict[str, Any],
    classifier: Any | None = None,
    classifier_path: str | Path = DEFAULT_CLASSIFIER_PATH,
    default_currency: str = "PKR",
    default_payment_method: str = "unknown",
    default_monthly_income: float = 0.0,
) -> tuple[dict[str, Any], list[str]]:
    """Normalize a single expense/receipt record and fill missing category via ML.

    Args:
        record: Raw dictionary from receipt scanner or manual entry.
        classifier: Optional pre-loaded classifier pipeline.
        classifier_path: Fallback path to load classifier if `classifier` is None.
        default_currency: Default currency code when missing.
        default_payment_method: Default payment method when missing.
        default_monthly_income: Default monthly income when missing.

    Returns:
        Tuple of `(normalized_record, warnings)`.
    """
    warnings: list[str] = []

    tx_id = _clean_text_value(record.get("transaction_id"), default="", lowercase=False)
    customer_id = _clean_text_value(
        record.get("customer_id"), default="unknown", lowercase=False
    )

    tx_date = _normalize_date_str(record.get("transaction_date"))
    if tx_date is None:
        warnings.append("Missing or invalid transaction_date; review required.")

    amount = _normalize_number(record.get("amount"))
    if amount is None:
        warnings.append("Missing or non-numeric amount; review required.")
    elif amount <= 0:
        warnings.append(f"Non-positive amount ({amount}); verify before saving.")

    currency = _clean_text_value(
        record.get("currency"), default=default_currency, lowercase=False
    ).upper()
    payment_method = _clean_text_value(
        record.get("payment_method"), default=default_payment_method, lowercase=True
    ).replace(" ", "_")
    merchant_name = _clean_text_value(
        record.get("merchant_name"), default="unknown", lowercase=True
    )
    item_description = _clean_text_value(
        record.get("item_description"), default="unknown", lowercase=True
    )

    income_val = _normalize_number(record.get("customer_monthly_income"))
    monthly_income = float(income_val) if income_val is not None else float(default_monthly_income)

    category = _normalize_category(record.get("category"))
    category_predicted = False

    if category is None:
        clf = classifier if classifier is not None else load_category_classifier(classifier_path)
        if clf is not None:
            featured = _build_classifier_features(
                record=record,
                tx_date=tx_date,
                amount=amount,
                currency=currency,
                payment_method=payment_method,
                merchant_name=merchant_name,
                item_description=item_description,
                monthly_income=monthly_income,
            )
            category = str(clf.predict(featured)[0])
            category_predicted = True
        else:
            category = "miscellaneous"
            warnings.append(
                "Category missing and classifier artifact not found; defaulted to 'miscellaneous'."
            )

    is_misc = category == "miscellaneous"
    risk_val = _normalize_number(record.get("miscellaneous_risk_score"))
    risk_score = float(risk_val) if risk_val is not None else (0.8 if is_misc else 0.1)

    normalized = {
        "transaction_id": tx_id,
        "customer_id": customer_id,
        "transaction_date": tx_date,
        "amount": amount,
        "currency": currency,
        "payment_method": payment_method,
        "merchant_name": merchant_name,
        "item_description": item_description,
        "category": category,
        "is_miscellaneous": is_misc,
        "miscellaneous_risk_score": risk_score,
        "customer_monthly_income": monthly_income,
        "category_predicted": category_predicted,
    }
    return normalized, warnings


def normalize_records_batch(
    records: list[dict[str, Any]],
    classifier_path: str | Path = DEFAULT_CLASSIFIER_PATH,
    default_currency: str = "PKR",
    default_payment_method: str = "unknown",
    default_monthly_income: float = 0.0,
) -> list[dict[str, Any]]:
    """Normalize a list of expense records and attach warnings to each item.

    Args:
        records: List of raw record dictionaries.
        classifier_path: Path to `.joblib` classifier pipeline.
        default_currency: Default currency code when missing.
        default_payment_method: Default payment method when missing.
        default_monthly_income: Default monthly income when missing.

    Returns:
        List of normalized record dictionaries including a 'warnings' list.
    """
    clf = load_category_classifier(classifier_path)
    results: list[dict[str, Any]] = []
    for rec in records:
        norm_rec, warns = normalize_expense_record(
            rec,
            classifier=clf,
            classifier_path=classifier_path,
            default_currency=default_currency,
            default_payment_method=default_payment_method,
            default_monthly_income=default_monthly_income,
        )
        norm_rec["warnings"] = warns
        results.append(norm_rec)
    return results