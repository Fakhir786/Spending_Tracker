"""Data preprocessing and cleaning helpers for the Personal Spending Tracker.

This module takes raw expense data (either a pandas DataFrame or a raw CSV file),
cleans text, numbers, dates, booleans, and customer IDs, and saves the cleaned
dataset to `expenses_clean.csv`.
"""

from pathlib import Path
import re
import pandas as pd


# Resolve F:\FAKHIR\Projects\Spending_Tracker from back_end\src\back_end\data_cleaner.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = PROJECT_ROOT / "back_end"
DEFAULT_RAW_CSV_PATH = BACKEND_ROOT / "data" / "raw" / "expenses_raw.csv"
DEFAULT_CLEAN_CSV_PATH = BACKEND_ROOT / "data" / "processed" / "expenses_clean.csv"


def _clean_text(
    series: pd.Series, fill_value: str = "unknown", lowercase: bool = True
) -> pd.Series:
    """Clean text columns by trimming spaces, collapsing whitespace, and filling blanks.

    Args:
        series: Input pandas Series containing text or missing values.
        fill_value: Value used when a row is empty or missing.
        lowercase: Whether to convert text to lowercase.

    Returns:
        Cleaned pandas Series.
    """
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.replace(
        {"": pd.NA, "nan": pd.NA, "None": pd.NA, "null": pd.NA, "N/A": pd.NA, "n/a": pd.NA}
    )
    if lowercase:
        cleaned = cleaned.str.lower()
    # Collapse multiple spaces/tabs/newlines into a single space.
    cleaned = cleaned.str.replace(r"\s+", " ", regex=True)
    return cleaned.fillna(fill_value)


def _extract_customer_id_number(value: object) -> str:
    """Extract only the numeric ID from a customer ID value.

    Examples:
        - `101` -> `"101"`
        - `"101.0"` -> `"101"`
        - `"CUST-101"` -> `"101"`
        - `"cust_42"` -> `"42"`
        - missing or no number -> `"unknown"`

    Args:
        value: Raw customer ID value from a CSV or record.

    Returns:
        Numeric ID string (e.g. `"101"`) or `"unknown"`.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "unknown"

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "n/a", "unknown"}:
        return "unknown"

    # Drop trailing ".0" from float-like strings such as "101.0" before extracting digits.
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", maxsplit=1)[0]

    # Pull out only the digits so prefixes like "cust-" or "CUST_" are stripped.
    match = re.search(r"\d+", text)
    if not match:
        return "unknown"

    return match.group(0)


def _clean_customer_id_series(series: pd.Series) -> pd.Series:
    """Apply `_extract_customer_id_number` across an entire `customer_id` column.

    Args:
        series: Raw `customer_id` column from the expenses DataFrame.

    Returns:
        Series containing only numeric customer IDs (or `"unknown"`).
    """
    return series.apply(_extract_customer_id_number).astype("string")


def _clean_currency_number(series: pd.Series) -> pd.Series:
    """Convert currency strings (like `$1,250.50`, `PKR 500`, or `(80.00)`) into floats.

    Args:
        series: Raw numeric or currency-formatted Series.

    Returns:
        Numeric pandas Series (`float64`), with unparseable values set to NaN.
    """
    raw = series.astype("string").str.strip()
    # Parentheses around a number in accounting notation often mean negative, e.g. "(50.00)".
    negative_parens = raw.str.match(r"^\(.*\)$", na=False)

    stripped = raw.str.replace(
        r"[\$€£¥₹,]|PKR|USD|EUR|GBP|Rs\.?", "", regex=True
    )
    stripped = stripped.str.replace(r"^\(|\)$", "", regex=True).str.strip()
    stripped = stripped.replace(
        {"": pd.NA, "nan": pd.NA, "None": pd.NA, "N/A": pd.NA, "err": pd.NA}
    )

    values = pd.to_numeric(stripped, errors="coerce")
    values = values.where(~negative_parens, -values.abs())
    return values


def _clean_bool_series(series: pd.Series) -> pd.Series:
    """Convert text/numeric truthy and falsy values into nullable booleans.

    Args:
        series: Series containing values like `true`/`false`, `1`/`0`, or `yes`/`no`.

    Returns:
        Nullable boolean Series (`boolean` dtype).
    """
    normalized = series.astype("string").str.strip().str.lower()
    mapping = {
        "true": True,
        "1": True,
        "yes": True,
        "y": True,
        "false": False,
        "0": False,
        "no": False,
        "n": False,
    }
    return normalized.map(mapping).astype("boolean")


def clean_expenses_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize an expenses DataFrame for downstream analysis and ML.

    Args:
        df: Raw expenses DataFrame.

    Returns:
        Cleaned copy of the DataFrame with numeric-only `customer_id` values.
    """
    cleaned = df.copy()

    # Standardize column names to clean snake_case.
    cleaned.columns = [
        re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")
        for col in cleaned.columns
    ]

    # Store only numeric IDs in `customer_id`.
    if "customer_id" in cleaned.columns:
        cleaned["customer_id"] = _clean_customer_id_series(cleaned["customer_id"])

    # Normalize transaction dates into ISO format (YYYY-MM-DD) when present.
    if "transaction_date" in cleaned.columns:
        parsed_dates = pd.to_datetime(
            cleaned["transaction_date"], format="mixed", errors="coerce"
        )
        cleaned["transaction_date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    # Clean numeric columns.
    for num_col in ["amount", "customer_monthly_income", "miscellaneous_risk_score"]:
        if num_col in cleaned.columns:
            cleaned[num_col] = _clean_currency_number(cleaned[num_col])

    # Clean text columns.
    for text_col, default_val in [
        ("merchant_name", "unknown"),
        ("item_description", "unknown"),
        ("payment_method", "unknown"),
        ("category", "miscellaneous"),
    ]:
        if text_col in cleaned.columns:
            cleaned[text_col] = _clean_text(
                cleaned[text_col], fill_value=default_val, lowercase=True
            )

    if "currency" in cleaned.columns:
        cleaned["currency"] = _clean_text(
            cleaned["currency"], fill_value="PKR", lowercase=False
        ).str.upper()

    # Clean boolean flags if present.
    if "is_miscellaneous" in cleaned.columns:
        cleaned["is_miscellaneous"] = _clean_bool_series(cleaned["is_miscellaneous"])

    # Drop exact duplicate rows so repeated loads don't double-count spend.
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def clean_csv_file(
    input_csv_path: str | Path = DEFAULT_RAW_CSV_PATH,
    output_csv_path: str | Path = DEFAULT_CLEAN_CSV_PATH,
) -> Path:
    """Read a raw expenses CSV, clean it, and write the cleaned CSV to disk.

    Args:
        input_csv_path: Path to the raw input CSV file.
        output_csv_path: Path where the cleaned CSV file will be saved.

    Returns:
        Path to the saved cleaned CSV file.
    """
    src_path = Path(input_csv_path)
    dst_path = Path(output_csv_path)

    if not src_path.exists():
        raise FileNotFoundError(f"Raw expenses CSV not found: {src_path}")

    raw_df = pd.read_csv(src_path)
    cleaned_df = clean_expenses_df(raw_df)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(dst_path, index=False)
    return dst_path