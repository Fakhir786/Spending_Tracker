from pathlib import Path
import pandas as pd



PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = PROJECT_ROOT / "back_end"
PROCESSED_DATA_DIR = BACKEND_ROOT / "data" / "processed"
ARTIFACTS_DIR = BACKEND_ROOT / "artifacts"

DEFAULT_CLEAN_EXPENSES_PATH = PROCESSED_DATA_DIR / "expenses_clean.csv"


def _load_expenses_dataframe(csv_path: Path) -> pd.DataFrame:
    """Load the cleaned expenses CSV and prepare a numeric amount column.

    Reads the CSV from disk, converts 'amount' to numeric values, and drops rows
    where 'amount' cannot be parsed as a valid number so totals and averages stay accurate.

    Args:
        csv_path: Path to the cleaned expenses CSV file.

    Returns:
        A DataFrame ready for spending analysis, or an empty DataFrame if missing.
    """
    # Return an empty table if the cleaned dataset has not been generated yet
    if not csv_path.exists():
        print(f"Cleaned expenses file not found: {csv_path}")
        return pd.DataFrame()

    df = pd.read_csv(csv_path)
    if df.empty or "amount" not in df.columns:
        return df

    # Convert amounts safely to numbers and remove invalid numeric rows
    df = df.copy()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["amount"]).reset_index(drop=True)
    return df


def summarize_overall_spending(df: pd.DataFrame) -> dict[str, float | int]:
    """Calculate high-level spending totals and averages across all records.

    Computes total transaction count, total spend, average spend per transaction,
    and median spend per transaction using standard pandas aggregations.

    Args:
        df: Expenses DataFrame containing an 'amount' column.

    Returns:
        Dictionary with 'transaction_count', 'total_spent', 'average_spent',
        and 'median_spent'.
    """
    if df.empty or "amount" not in df.columns:
        return {
            "transaction_count": 0,
            "total_spent": 0.0,
            "average_spent": 0.0,
            "median_spent": 0.0,
        }

    amounts = pd.to_numeric(df["amount"], errors="coerce").dropna()
    if amounts.empty:
        return {
            "transaction_count": 0,
            "total_spent": 0.0,
            "average_spent": 0.0,
            "median_spent": 0.0,
        }

    return {
        "transaction_count": int(len(amounts)),
        "total_spent": round(float(amounts.sum()), 2),
        "average_spent": round(float(amounts.mean()), 2),
        "median_spent": round(float(amounts.median()), 2),
    }


def summarize_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Group expenses by category and compute total, count, and share of spend.

    Groups rows by 'category' (filling missing category labels with 'unknown'),
    calculates total spend, transaction count, and percentage share of total spend,
    and sorts from highest to lowest total spend.

    Args:
        df: Expenses DataFrame containing 'category' and 'amount' columns.

    Returns:
        Summary DataFrame with columns ['category', 'total_amount', 'tx_count', 'share_pct'].
    """
    columns = ["category", "total_amount", "tx_count", "share_pct"]
    if df.empty or "amount" not in df.columns:
        return pd.DataFrame(columns=columns)

    work = df.copy()
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work = work.dropna(subset=["amount"])

    # Use 'unknown' if a category column is missing or has blank entries
    if "category" in work.columns:
        categories = work["category"].fillna("unknown").astype(str).str.strip()
        categories = categories.replace("", "unknown")
    else:
        categories = pd.Series(["unknown"] * len(work), index=work.index)

    work["category"] = categories

    # Aggregate total spend and transaction count per category
    grouped = (
        work.groupby("category", as_index=False)["amount"]
        .agg(total_amount="sum", tx_count="count")
        .sort_values(by="total_amount", ascending=False)
        .reset_index(drop=True)
    )

    grand_total = float(grouped["total_amount"].sum())
    if grand_total > 0:
        grouped["share_pct"] = ((grouped["total_amount"] / grand_total) * 100).round(2)
    else:
        grouped["share_pct"] = 0.0

    grouped["total_amount"] = grouped["total_amount"].round(2)
    grouped["tx_count"] = grouped["tx_count"].astype(int)
    return grouped[columns]


def summarize_monthly_spending(df: pd.DataFrame) -> pd.DataFrame:
    """Group expenses by calendar month (YYYY-MM) to show monthly spend trends.

    Parses 'transaction_date' into calendar months, sums spending per month,
    counts transactions per month, and returns rows in chronological order.

    Args:
        df: Expenses DataFrame containing 'transaction_date' and 'amount' columns.

    Returns:
        Summary DataFrame with columns ['month', 'total_amount', 'tx_count'],
        sorted chronologically by 'month'.
    """
    columns = ["month", "total_amount", "tx_count"]
    if df.empty or "amount" not in df.columns or "transaction_date" not in df.columns:
        return pd.DataFrame(columns=columns)

    work = df.copy()
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    parsed_dates = pd.to_datetime(work["transaction_date"], errors="coerce")

    # Keep only rows that have both a valid amount and a valid date
    valid_mask = work["amount"].notna() & parsed_dates.notna()
    work = work.loc[valid_mask].copy()
    if work.empty:
        return pd.DataFrame(columns=columns)

    # Extract YYYY-MM string without regular expressions
    work["month"] = parsed_dates.loc[valid_mask].dt.strftime("%Y-%m")

    monthly = (
        work.groupby("month", as_index=False)["amount"]
        .agg(total_amount="sum", tx_count="count")
        .sort_values(by="month", ascending=True)
        .reset_index(drop=True)
    )

    monthly["total_amount"] = monthly["total_amount"].round(2)
    monthly["tx_count"] = monthly["tx_count"].astype(int)
    return monthly[columns]


def run_analytics(
    clean_path: str | Path = DEFAULT_CLEAN_EXPENSES_PATH,
) -> dict[str, object]:
    """Run all spending summary analyses and print a readable report to the console.

    Loads the cleaned expenses file, computes overall totals, category breakdowns,
    and monthly trends, prints each section clearly, and returns the results.

    Args:
        clean_path: Path to the cleaned expenses CSV file.

    Returns:
        Dictionary containing 'overall', 'by_category', and 'by_month' summaries.
    """
    df = _load_expenses_dataframe(Path(clean_path))

    overall = summarize_overall_spending(df)
    by_category = summarize_by_category(df)
    by_month = summarize_monthly_spending(df)

    print("\n=== Overall Spending Summary ===")
    for key, value in overall.items():
        print(f"  {key}: {value}")

    if not by_category.empty:
        print("\n=== Spending by Category ===")
        print(by_category.to_string(index=False))

    if not by_month.empty:
        print("\n=== Monthly Spending Trend ===")
        print(by_month.to_string(index=False))

    return {
        "overall": overall,
        "by_category": by_category,
        "by_month": by_month,
    }

def summarize_monthly_by_category(
    df: pd.DataFrame,
    categories: list[str] | None = None,
) -> pd.DataFrame:
    """Build a month-by-category spending table for single or multi-category trend lines.

    Groups transactions by calendar month ('YYYY-MM') and 'category', pivots
    categories into columns with missing months filled as 0.0, and optionally
    filters to one selected category (such as ['miscellaneous']) or multiple
    categories for side-by-side comparison.

    Args:
        df: Expenses DataFrame with 'transaction_date', 'category', and 'amount'.
        categories: Optional list of category names to include. Pass None for all.

    Returns:
        DataFrame with 'month' as the first column and one numeric column per
        selected category, sorted chronologically.
    """
    required = {"transaction_date", "category", "amount"}
    if df.empty or not required.issubset(df.columns):
        return pd.DataFrame(columns=["month"])

    work = df.copy()
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    parsed_dates = pd.to_datetime(work["transaction_date"], errors="coerce")
    valid = work["amount"].notna() & parsed_dates.notna()
    work = work.loc[valid].copy()
    if work.empty:
        return pd.DataFrame(columns=["month"])

    work["month"] = parsed_dates.loc[valid].dt.strftime("%Y-%m")
    work["category"] = (
        work["category"].fillna("unknown").astype(str).str.strip().replace("", "unknown")
    )

    if categories:
        wanted = {cat.strip().lower() for cat in categories if cat.strip()}
        work = work[work["category"].str.lower().isin(wanted)]
        if work.empty:
            return pd.DataFrame(columns=["month"])

    pivoted = (
        work.pivot_table(
            index="month",
            columns="category",
            values="amount",
            aggfunc="sum",
            fill_value=0.0,
        )
        .sort_index()
        .round(2)
        .reset_index()
    )
    pivoted.columns.name = None
    return pivoted

if __name__ == "__main__":
    run_analytics()