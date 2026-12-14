from pathlib import Path
import pandas as pd



PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_DIR = PROJECT_ROOT / "back_end" / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "back_end" / "data" / "processed"

DEFAULT_RAW_PATH = RAW_DATA_DIR / "expenditure_dataset.csv"
DEFAULT_CLEAN_PATH = PROCESSED_DATA_DIR / "expenses_clean.csv"


def _load_csv_safely(csv_path: Path) -> pd.DataFrame | None:
    """Read a CSV file from disk without crashing if the file is missing.

    Checks whether the target path exists before calling pandas so missing
    raw or processed files print a clear message instead of raising FileNotFoundError.

    Args:
        csv_path: Full path to the CSV file to load.

    Returns:
        A DataFrame with the CSV contents if found, or None if the file does not exist.
    """
    # Check existence with pathlib before reading
    if not csv_path.exists():
        print(f"File not found: {csv_path}")
        return None

    return pd.read_csv(csv_path)


def _print_basic_overview(df: pd.DataFrame, label: str) -> None:
    """Display a quick structural summary of a DataFrame in the console.

    Prints total rows and columns, lists all column names, and reports only
    the columns that contain one or more missing values (NaN).

    Args:
        df: Expense DataFrame to inspect.
        label: Friendly section header such as 'Raw Expenses' or 'Cleaned Expenses'.
    """
    print(f"\n=== {label} Overview ===")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)}")
    print("Columns:", list(df.columns))

    # Count missing values per column and show only columns with missing data
    missing_counts = df.isna().sum()
    missing_cols = {
        col: int(count) for col, count in missing_counts.items() if count > 0
    }
    print("Missing values by column:", missing_cols if missing_cols else "None")


def _print_numeric_summary(df: pd.DataFrame, column_name: str) -> None:
    """Compute and print basic statistics for a numeric column if present.

    Safely coerces values to numbers first so messy text does not break math,
    then prints count, total sum, mean, minimum, and maximum rounded to 2 decimals.

    Args:
        df: DataFrame holding the target column.
        column_name: Name of the numeric column to summarize (for example, 'amount').
    """
    if column_name not in df.columns:
        return

    # Convert safely to numbers so non-numeric text becomes NaN
    values = pd.to_numeric(df[column_name], errors="coerce").dropna()
    if values.empty:
        print(f"\nNo valid numeric values in '{column_name}'.")
        return

    print(f"\n--- Summary for '{column_name}' ---")
    print(f"Count: {len(values)}")
    print(f"Total: {values.sum():.2f}")
    print(f"Mean:  {values.mean():.2f}")
    print(f"Min:   {values.min():.2f}")
    print(f"Max:   {values.max():.2f}")


def _print_top_values(
    df: pd.DataFrame, column_name: str, top_n: int = 5
) -> None:
    """Print the most common values and their counts for a text or label column.

    Fills blank entries with 'missing' and trims outer whitespace before counting
    so near-identical labels do not split unnecessarily.

    Args:
        df: DataFrame holding the target column.
        column_name: Name of the column to count (for example, 'category').
        top_n: How many top-ranked values to display.
    """
    if column_name not in df.columns:
        return

    # Normalize text lightly for clean grouping without regex
    cleaned_series = df[column_name].fillna("missing").astype(str).str.strip()
    counts = cleaned_series.value_counts().head(top_n)

    print(f"\n--- Top {top_n} values in '{column_name}' ---")
    for label, count in counts.items():
        print(f"  {label}: {int(count)}")


def run_eda(
    raw_path: str | Path = DEFAULT_RAW_PATH,
    clean_path: str | Path = DEFAULT_CLEAN_PATH,
) -> dict[str, pd.DataFrame | None]:
    """Run exploratory checks on the raw and cleaned expense datasets.

    Loads whichever CSV files exist on disk and prints an overview, numeric
    summary for 'amount', and top value counts for key columns.

    Args:
        raw_path: Path to the raw expenditure CSV file.
        clean_path: Path to the cleaned expenses CSV file.

    Returns:
        Dictionary containing 'raw_df' and 'clean_df' (each a DataFrame or None).
    """
    raw_file = Path(raw_path)
    clean_file = Path(clean_path)

    # Load and inspect raw dataset if available
    raw_df = _load_csv_safely(raw_file)
    if raw_df is not None:
        _print_basic_overview(raw_df, "Raw Expenses")
        _print_numeric_summary(raw_df, "amount")
        _print_top_values(raw_df, "category", top_n=5)

    # Load and inspect cleaned dataset if available
    clean_df = _load_csv_safely(clean_file)
    if clean_df is not None:
        _print_basic_overview(clean_df, "Cleaned Expenses")
        _print_numeric_summary(clean_df, "amount")
        _print_top_values(clean_df, "category", top_n=5)
        _print_top_values(clean_df, "merchant_name", top_n=5)

    return {"raw_df": raw_df, "clean_df": clean_df}


if __name__ == "__main__":
    run_eda()