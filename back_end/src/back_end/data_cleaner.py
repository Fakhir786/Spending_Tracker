from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "expenditure_dataset.csv"
DEFAULT_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "expenses_clean.csv"

# Map raw category variations to standard category names
CATEGORY_ALIASES = {
    # Miscellaneous
    "misc": "miscellaneous",
    "misc.": "miscellaneous",
    "miscellaneous": "miscellaneous",
    "other": "miscellaneous",
    "uncategorized": "miscellaneous",
    # Healthcare
    "health": "healthcare",
    "healthcare": "healthcare",
    "medical": "healthcare",
    "pharmacy": "healthcare",
    "healthcare & pharmacy": "healthcare",
    # Groceries
    "grocery": "groceries",
    "groceries": "groceries",
    "food-groceries": "groceries",
    "food & groceries": "groceries",
    # Utilities & Bills
    "utilities": "utilities_and_bills",
    "utility": "utilities_and_bills",
    "bills": "utilities_and_bills",
    "utilities & bills": "utilities_and_bills",
    "utilities_and_bills": "utilities_and_bills",
    # Food & Dining
    "dining": "food_and_dining",
    "food": "food_and_dining",
    "food & drink": "food_and_dining",
    "cafe/dining": "food_and_dining",
    "dining & coffee": "food_and_dining",
    "food_and_dining": "food_and_dining",
    # Transportation & Fuel
    "transport": "transportation",
    "transportation": "transportation",
    "transport & fuel": "transportation",
    "fuel/transit": "transportation",
    "travel": "transportation",
    # Shopping & Apparel
    "shopping": "shopping",
    "shopping & apparel": "shopping",
    "apparel": "shopping",
    "clothing": "shopping",
    # Entertainment & Subscriptions
    "entertainment": "entertainment",
    "entertainment & subscriptions": "entertainment",
    "subscriptions": "entertainment",
    "media": "entertainment",
}

MISSING_TEXTS = {"", "nan", "none", "null", "n/a"}

CURRENCY_SYMBOLS_AND_CODES = [
    "PKR",
    "USD",
    "EUR",
    "GBP",
    "$",
    "€",
    "£",
    "¥",
    "₹",
    ",",
]
INVALID_NUMBER_TEXTS = {"", "nan", "none", "n/a", "err"}

BOOL_MAP = {
    "true": True,
    "1": True,
    "yes": True,
    "y": True,
    "false": False,
    "0": False,
    "no": False,
    "n": False,
}


def _clean_text(
    series: pd.Series, fill_value: str = "unknown", lowercase: bool = True
) -> pd.Series:
    """Clean text values in a pandas Series and replace missing-like text.

    Args:
        series: Input column of values to clean.
        fill_value: Value used when an entry is blank or placeholder text.
        lowercase: Whether to convert text to lowercase.

    Returns:
        A cleaned pandas Series keeping the original index.
    """
    cleaned_values = []

    # Clean each entry step by step for readability
    for item in series.fillna(""):
        text = str(item).strip()  # Remove leading and trailing spaces

        if lowercase:
            text = text.lower()  # Standardize letter casing if requested

        # Collapse multiple spaces or tabs into single spaces without regex
        text = " ".join(text.split())

        # Replace blank or placeholder strings with fill_value
        if text.lower() in MISSING_TEXTS:
            cleaned_values.append(fill_value)
        else:
            cleaned_values.append(text)

    # Preserve original row index so the Series matches the DataFrame
    return pd.Series(cleaned_values, index=series.index)


def _clean_currency_number(series: pd.Series) -> pd.Series:
    """Convert currency-formatted strings in a Series into float numbers.

    Args:
        series: Input Series containing numbers, currency symbols, or blanks.

    Returns:
        A pandas Series of floats with invalid entries set to NaN.
    """
    cleaned_numbers = []

    for item in series.fillna(""):
        text = str(item).strip()

        # Detect negative numbers written in parentheses, like (500.00)
        is_negative = text.startswith("(") and text.endswith(")")
        if is_negative:
            text = text[1:-1].strip()

        # Remove currency symbols, codes, and commas
        for token in CURRENCY_SYMBOLS_AND_CODES:
            text = text.replace(token, "")

        text = text.strip()

        # Treat blank or error text as missing (NaN)
        if text.lower() in INVALID_NUMBER_TEXTS:
            cleaned_numbers.append(float("nan"))
            continue

        # Convert cleaned string to float safely
        try:
            value = float(text)
        except ValueError:
            cleaned_numbers.append(float("nan"))
            continue

        # Make value negative if it was wrapped in parentheses
        if is_negative:
            value = -abs(value)

        cleaned_numbers.append(value)

    return pd.Series(cleaned_numbers, index=series.index, dtype="float64")


def _clean_bool_series(series: pd.Series) -> pd.Series:
    """Convert text or number-like values in a Series into boolean values.

    Args:
        series: Input Series containing boolean-like values such as 'yes', 'no', '1', or '0'.

    Returns:
        A pandas Series with True/False values and None where conversion is not possible.
    """
    cleaned_bools = []

    # Check each value in the column one by one
    for item in series.fillna(""):
        text = str(item).strip().lower()

        # Map recognized strings to True or False; otherwise keep None
        if text in BOOL_MAP:
            cleaned_bools.append(BOOL_MAP[text])
        else:
            cleaned_bools.append(None)

    return pd.Series(cleaned_bools, index=series.index, dtype="object")


def clean_expenses_df(
    df: pd.DataFrame, drop_non_positive_amount: bool = False
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean a raw expenses DataFrame and return the cleaned table and row counts.

    Args:
        df: Raw expenses DataFrame to clean.
        drop_non_positive_amount: If True, remove rows where amount is <= 0.

    Returns:
        A tuple of (cleaned_df, report) where report tracks row counts at each step.
    """
    report: dict[str, int] = {"initial_rows": len(df)}
    out = df.copy()  # Work on a copy so the original DataFrame is not modified

    # 1. Standardize column names to lowercase with underscores
    new_columns = []
    for col in out.columns:
        clean_col = "_".join(str(col).strip().lower().split())
        new_columns.append(clean_col)
    out.columns = new_columns

    # 2. Remove completely empty rows and exact duplicate rows
    out = out.dropna(how="all")
    report["after_blank_drop"] = len(out)

    out = out.drop_duplicates()
    report["after_exact_dedup"] = len(out)

    # 3. Clean IDs and remove duplicate transaction IDs if present
    if "transaction_id" in out.columns:
        out["transaction_id"] = _clean_text(
            out["transaction_id"], fill_value="", lowercase=False
        )
        out = out.drop_duplicates(subset=["transaction_id"], keep="first")

    if "customer_id" in out.columns:
        out["customer_id"] = _clean_text(
            out["customer_id"], fill_value="unknown", lowercase=False
        )
    report["after_id_dedup"] = len(out)

    # 4. Parse dates and format valid ones as YYYY-MM-DD
    if "transaction_date" in out.columns:
        parsed_dates = pd.to_datetime(
            out["transaction_date"], format="mixed", errors="coerce"
        )
        out = out[parsed_dates.notna()].copy()
        out["transaction_date"] = parsed_dates.loc[out.index].dt.strftime("%Y-%m-%d")
    report["after_valid_date"] = len(out)

    # 5. Clean numeric amounts and fill missing monthly income with the median
    if "amount" in out.columns:
        out["amount"] = _clean_currency_number(out["amount"])
        out = out[out["amount"].notna()].copy()
        if drop_non_positive_amount:
            out = out[out["amount"] > 0].copy()
    report["after_valid_amount"] = len(out)

    if "customer_monthly_income" in out.columns:
        income = _clean_currency_number(out["customer_monthly_income"])
        median_income = income.median()
        fallback_income = median_income if pd.notna(median_income) else 0.0
        out["customer_monthly_income"] = income.fillna(fallback_income)

    # 6. Clean text fields and map category aliases to standard names
    if "merchant_name" in out.columns:
        out["merchant_name"] = _clean_text(
            out["merchant_name"], fill_value="unknown", lowercase=True
        )

    if "item_description" in out.columns:
        out["item_description"] = _clean_text(
            out["item_description"], fill_value="unknown", lowercase=True
        )

    if "currency" in out.columns:
        cleaned_currency = _clean_text(
            out["currency"], fill_value="unknown", lowercase=False
        )
        out["currency"] = cleaned_currency.str.upper()

    if "payment_method" in out.columns:
        cleaned_payment = _clean_text(
            out["payment_method"], fill_value="unknown", lowercase=True
        )
        out["payment_method"] = cleaned_payment.str.replace(" ", "_", regex=False)

    if "category" in out.columns:
        raw_cat = _clean_text(out["category"], fill_value="", lowercase=True)
        mapped_cat = raw_cat.replace(CATEGORY_ALIASES)

        # Keep only valid, non-empty categories
        valid_categories = []
        for cat_val in mapped_cat:
            if cat_val in ("", "unknown"):
                valid_categories.append(None)
            else:
                valid_categories.append(cat_val)

        out["category"] = pd.Series(valid_categories, index=out.index, dtype="object")
        out = out[out["category"].notna()].copy()
    report["after_valid_category"] = len(out)

    # 7. Clean optional extra columns if present
    if "is_miscellaneous" in out.columns:
        out["is_miscellaneous"] = _clean_bool_series(out["is_miscellaneous"])

    if "miscellaneous_risk_score" in out.columns:
        out["miscellaneous_risk_score"] = pd.to_numeric(
            out["miscellaneous_risk_score"], errors="coerce"
        )

    # Reset row index to 0, 1, 2, ...
    out = out.reset_index(drop=True)
    report["final_rows"] = len(out)
    return out, report


def clean_csv_file(
    input_path: str | Path = DEFAULT_RAW_PATH,
    output_path: str | Path = DEFAULT_PROCESSED_PATH,
    drop_non_positive_amount: bool = False,
) -> dict[str, int]:
    """Read a raw CSV file, clean its rows, and save the result to a CSV file.

    Args:
        input_path: Path to the raw input CSV file.
        output_path: Path to the output CSV file or output folder.
        drop_non_positive_amount: If True, remove rows where amount is <= 0.

    Returns:
        Dictionary of row counts from the cleaning step.
    """
    in_file = Path(input_path)
    out_file = Path(output_path)

    # If output_path is a folder (or has no file extension), save inside it as expenses_clean.csv
    if (out_file.exists() and out_file.is_dir()) or out_file.suffix == "":
        out_file = out_file / "expenses_clean.csv"

    # Create parent folders if they do not exist yet
    out_file.parent.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(in_file)
    cleaned_df, report = clean_expenses_df(
        raw_df, drop_non_positive_amount=drop_non_positive_amount
    )
    cleaned_df.to_csv(out_file, index=False)
    return report


if __name__ == "__main__":
    summary = clean_csv_file()
    print("Cleaning summary:", summary)
