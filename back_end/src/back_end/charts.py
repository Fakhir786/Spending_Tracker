from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd


# Resolve F:\FAKHIR\Projects\Spending_Tracker from back_end\src\back_end\charts.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = PROJECT_ROOT / "back_end"
PROCESSED_DATA_DIR = BACKEND_ROOT / "data" / "processed"
CHARTS_OUTPUT_DIR = BACKEND_ROOT / "artifacts" / "charts"

DEFAULT_CLEAN_EXPENSES_PATH = PROCESSED_DATA_DIR / "expenses_clean.csv"


def filter_expenses_for_chart(
    df: pd.DataFrame,
    customer_id: str | int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Filter expense rows by optional customer ID and optional date range.

    Normalizes `transaction_date` and `amount` first, applies `customer_id`
    filtering if provided, and applies inclusive `start_date` and/or `end_date`
    bounds when given.

    Args:
        df: Cleaned expense DataFrame containing transaction details.
        customer_id: Optional customer identifier to filter on.
        start_date: Optional inclusive start date string (e.g., '2025-01-01').
        end_date: Optional inclusive end date string (e.g., '2025-12-31').

    Returns:
        Filtered DataFrame with valid numeric `amount` and parsed `parsed_date`.
    """
    required = {"transaction_date", "amount"}
    if df.empty or not required.issubset(df.columns):
        return pd.DataFrame()

    work = df.copy()
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work["parsed_date"] = pd.to_datetime(work["transaction_date"], errors="coerce")
    work = work[work["amount"].notna() & work["parsed_date"].notna()].copy()

    # Filter by customer_id only when the user selects one
    if customer_id is not None and str(customer_id).strip() != "":
        if "customer_id" not in work.columns:
            return pd.DataFrame()
        target_id = str(customer_id).strip()
        work = work[work["customer_id"].astype(str).str.strip() == target_id]

    # Apply optional start_date filter
    if start_date is not None and str(start_date).strip() != "":
        parsed_start = pd.to_datetime(start_date, errors="coerce")
        if pd.notna(parsed_start):
            work = work[work["parsed_date"] >= parsed_start]

    # Apply optional end_date filter
    if end_date is not None and str(end_date).strip() != "":
        parsed_end = pd.to_datetime(end_date, errors="coerce")
        if pd.notna(parsed_end):
            work = work[work["parsed_date"] <= parsed_end]

    return work.reset_index(drop=True)


def summarize_category_spend_for_bar(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate filtered expenses by category for a bar chart.

    Args:
        filtered_df: Expense DataFrame already filtered by customer and/or dates.

    Returns:
        DataFrame with columns ['category', 'total_amount'] sorted descending.
    """
    if filtered_df.empty or "category" not in filtered_df.columns:
        return pd.DataFrame(columns=["category", "total_amount"])

    work = filtered_df.copy()
    work["category"] = (
        work["category"].fillna("unknown").astype(str).str.strip().replace("", "unknown")
    )

    summary = (
        work.groupby("category", as_index=False)["amount"]
        .agg(total_amount="sum")
        .sort_values("total_amount", ascending=False)
        .reset_index(drop=True)
    )
    summary["total_amount"] = summary["total_amount"].round(2)
    return summary


def _build_chart_subtitle(
    customer_id: str | int | None,
    start_date: str | None,
    end_date: str | None,
) -> str:
    """Build a readable subtitle showing the active customer and date filters.

    Args:
        customer_id: Selected customer ID or None.
        start_date: Optional start date string.
        end_date: Optional end date string.

    Returns:
        Formatted subtitle string for the bar chart.
    """
    customer_label = (
        f"Customer: {str(customer_id).strip()}"
        if customer_id is not None and str(customer_id).strip() != ""
        else "Customer: All"
    )
    start_label = (
        str(start_date).strip()
        if start_date is not None and str(start_date).strip() != ""
        else "Beginning"
    )
    end_label = (
        str(end_date).strip()
        if end_date is not None and str(end_date).strip() != ""
        else "Latest"
    )
    return f"{customer_label} | Date Range: {start_label} to {end_label}"


def plot_customer_bar_chart(
    df: pd.DataFrame,
    customer_id: str | int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    output_dir: Path = CHARTS_OUTPUT_DIR,
    show: bool = False,
) -> Path | None:
    """Generate (and optionally display) a category bar chart for selected filters.

    Filters by `customer_id` and optional `start_date`/`end_date`, aggregates
    spend per category, saves a PNG image under `output_dir`, and calls
    `plt.show()` when `show=True`.

    Args:
        df: Cleaned expense DataFrame.
        customer_id: Optional customer ID chosen by the user.
        start_date: Optional start date filter.
        end_date: Optional end date filter.
        output_dir: Folder where the PNG chart is saved.
        show: Whether to display the interactive matplotlib window.

    Returns:
        Path to the saved PNG chart, or None if no rows match the filters.
    """
    if not show:
        matplotlib.use("Agg")

    filtered = filter_expenses_for_chart(
        df=df,
        customer_id=customer_id,
        start_date=start_date,
        end_date=end_date,
    )
    bar_data = summarize_category_spend_for_bar(filtered)
    if bar_data.empty:
        return None

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    customer_part = (
        f"cust_{str(customer_id).strip()}"
        if customer_id is not None and str(customer_id).strip() != ""
        else "all_customers"
    )
    out_path = target_dir / f"bar_chart_{customer_part}.png"

    subtitle = _build_chart_subtitle(customer_id, start_date, end_date)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(bar_data["category"], bar_data["total_amount"], width=0.6)
    ax.set_title(f"Spending by Category\n{subtitle}")
    ax.set_xlabel("Category")
    ax.set_ylabel("Total Spend")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)

    if show:
        plt.show()

    plt.close(fig)
    return out_path


def run_bar_chart_selection(
    clean_path: Path = DEFAULT_CLEAN_EXPENSES_PATH,
    customer_id: str | int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    show: bool = False,
) -> dict[str, object]:
    """Run bar chart generation for a chosen customer ID and optional dates.

    Args:
        clean_path: Path to `expenses_clean.csv`.
        customer_id: Optional customer ID filter.
        start_date: Optional start date filter.
        end_date: Optional end date filter.
        show: Whether to display the chart window after saving.

    Returns:
        Dictionary with filter summary, category totals, and saved chart path.
    """
    if not clean_path.exists():
        return {"status": "missing_clean_data", "path": str(clean_path)}

    df = pd.read_csv(clean_path)
    filtered = filter_expenses_for_chart(
        df=df,
        customer_id=customer_id,
        start_date=start_date,
        end_date=end_date,
    )
    bar_data = summarize_category_spend_for_bar(filtered)
    chart_path = plot_customer_bar_chart(
        df=df,
        customer_id=customer_id,
        start_date=start_date,
        end_date=end_date,
        show=show,
    )

    return {
        "customer_id": customer_id,
        "start_date": start_date,
        "end_date": end_date,
        "matching_rows": int(len(filtered)),
        "category_totals": bar_data.to_dict(orient="records"),
        "chart_path": str(chart_path) if chart_path else None,
    }


if __name__ == "__main__":
    # Example run: all customers, no date filter; pass customer_id / start_date / end_date as needed
    result = run_bar_chart_selection(show=False)
    print("Bar chart summary:", result)