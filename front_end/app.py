"""Streamlit frontend for the Personal Spending Tracker.

This file builds a web dashboard with three tabs:
1. Overview & Analytics: Shows overall spending stats and summary tables.
2. Category Bar Chart: Lets the user filter spending by customer and dates to view a bar chart.
3. Scan & Review Receipt: Extracts data from a receipt, lets the user fix any mistakes,
   and saves the verified transaction into `expenses_clean.csv`.
"""

from pathlib import Path
import sys
import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------------
# 1. Folder Path Setup
# ---------------------------------------------------------------------------
# Find where this `app.py` file is saved on the computer.
APP_DIR = Path(__file__).resolve().parent

# If `app.py` is inside a `front_end` folder, go up one level to reach the main project folder.
PROJECT_ROOT = APP_DIR.parent if APP_DIR.name == "front_end" else APP_DIR

# Point to the `back_end` folder and its `src` subfolder where our Python modules live.
BACKEND_ROOT = PROJECT_ROOT / "back_end"
SRC_DIR = BACKEND_ROOT / "src"

# Add `back_end/src` to Python's search path so we can import `back_end.*` cleanly.
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Import our custom backend functions for analytics, charts, ML, OCR scanning, and review.
from back_end.analytics import (
    summarize_by_category,
    summarize_monthly_spending,
    summarize_overall_spending,
)
from back_end.charts import filter_expenses_for_chart, plot_customer_bar_chart
from back_end.normalizer import load_category_classifier, normalize_expense_record
from back_end.receipt_scanner import scan_receipt
from back_end.review import apply_manual_corrections, append_record_to_csv


# Path to the cleaned expense CSV file that powers all charts and summaries.
CLEAN_CSV_PATH = BACKEND_ROOT / "data" / "processed" / "expenses_clean.csv"


# ---------------------------------------------------------------------------
# 2. Cached Helper Functions (Speeds up the UI)
# ---------------------------------------------------------------------------
@st.cache_data
def load_expenses(csv_path: str) -> pd.DataFrame:
    """Load the cleaned expenses CSV file into a pandas DataFrame.

    `@st.cache_data` remembers the loaded table in memory so Streamlit does not
    re-read the CSV file from disk every time the user clicks a button or dropdown.

    Args:
        csv_path: String path to `expenses_clean.csv`.

    Returns:
        A pandas DataFrame of expenses, or an empty DataFrame if the file does not exist.
    """
    path = Path(csv_path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_resource
def get_classifier():
    """Load the trained machine learning category classifier once.

    `@st.cache_resource` keeps the ML model loaded in memory across page reruns
    so we don't reload the `.joblib` file repeatedly.

    Returns:
        The loaded scikit-learn classifier pipeline, or None if not trained yet.
    """
    return load_category_classifier()


# ---------------------------------------------------------------------------
# 3. Page Setup & Initial Data Check
# ---------------------------------------------------------------------------
# Configure the browser tab title and make the layout use the full screen width.
st.set_page_config(page_title="Spending Tracker", layout="wide")
st.title("Personal Spending Tracker")

# Load the cleaned dataset. If it is missing or empty, show a warning and stop the app.
df = load_expenses(str(CLEAN_CSV_PATH))
if df.empty:
    st.warning(f"No cleaned expense data found at {CLEAN_CSV_PATH}.")
    st.stop()

# Create three separate navigation tabs at the top of the dashboard.
tab_overview, tab_chart, tab_scanner = st.tabs(
    ["Overview & Analytics", "Category Bar Chart", "Scan & Review Receipt"]
)


# ---------------------------------------------------------------------------
# 4. Tab 1: Overview & Analytics
# ---------------------------------------------------------------------------
with tab_overview:
    st.subheader("Spending Summary")
    # Display overall KPIs (such as total spend, average transaction, and row count).
    st.write(summarize_overall_spending(df))

    # Split the screen into two side-by-side columns for summary tables.
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**By Category**")
        # Show total spending grouped by expense category.
        st.dataframe(summarize_by_category(df), use_container_width=True)
    with col2:
        st.markdown("**Monthly Spending**")
        # Show total spending grouped by calendar month.
        st.dataframe(summarize_monthly_spending(df), use_container_width=True)


# ---------------------------------------------------------------------------
# 5. Tab 2: Interactive Category Bar Chart
# ---------------------------------------------------------------------------
with tab_chart:
    st.subheader("Customer Category Bar Chart")

    # Build a dropdown list starting with "All", followed by unique customer IDs from the CSV.
    customer_options = ["All"]
    if "customer_id" in df.columns:
        ids = sorted(df["customer_id"].dropna().astype(str).unique().tolist())
        customer_options.extend(ids)

    selected_customer = st.selectbox("Select Customer ID", customer_options)
    # Convert "All" into `None` because our backend uses `None` to mean "no customer filter".
    customer_filter = None if selected_customer == "All" else selected_customer

    # Let the user optionally turn on start/end date filtering.
    use_date_filter = st.checkbox("Filter by start and end date", value=False)
    start_date_str: str | None = None
    end_date_str: str | None = None

    if use_date_filter:
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            start_val = st.date_input("Start Date")
            # Convert Python date object to an ISO string like "2026-01-15".
            start_date_str = start_val.isoformat() if start_val else None
        with d_col2:
            end_val = st.date_input("End Date")
            end_date_str = end_val.isoformat() if end_val else None

    # Preview how many rows match the selected customer and date filters.
    filtered_preview = filter_expenses_for_chart(
        df=df,
        customer_id=customer_filter,
        start_date=start_date_str,
        end_date=end_date_str,
    )
    st.caption(f"Matching rows: {len(filtered_preview)}")

    # Generate the bar chart image on disk and display it in the UI.
    chart_path = plot_customer_bar_chart(
        df=df,
        customer_id=customer_filter,
        start_date=start_date_str,
        end_date=end_date_str,
        show=False,
    )
    if chart_path and Path(chart_path).exists():
        st.image(str(chart_path), use_container_width=True)
    else:
        st.info("No matching transactions found for the selected filters.")


# ---------------------------------------------------------------------------
# 6. Tab 3: Receipt Scanner & Human-in-the-Loop Review
# ---------------------------------------------------------------------------
with tab_scanner:
    st.subheader("Scan Receipt & Human-in-the-Loop Review")

    # Optional Gemini API key input (`type="password"` hides the key characters on screen).
    api_key_input = st.text_input(
        "Gemini API Key (optional — leave blank for local fallback)",
        type="password",
    )

    # Allow the user to paste raw receipt text OR upload a receipt file (or both).
    raw_text_input = st.text_area("Receipt Text (optional)")
    uploaded_file = st.file_uploader(
        "Upload Receipt File",
        type=["png", "jpg", "jpeg", "jfif", "webp", "pdf", "txt", "csv", "json"],
    )

    # Step A: Extract fields from the receipt and normalize them into our standard schema.
    if st.button("Scan & Normalize"):
        temp_file_path: Path | None = None

        # If a file was uploaded in the browser, save it temporarily so `scan_receipt` can read it.
        if uploaded_file is not None:
            temp_dir = BACKEND_ROOT / "artifacts" / "uploads"
            temp_dir.mkdir(parents=True, exist_ok=True)
            temp_file_path = temp_dir / uploaded_file.name
            temp_file_path.write_bytes(uploaded_file.getvalue())

        # Extract raw fields using Gemini (if API key provided) or local text fallback.
        scanned = scan_receipt(
            image_input=temp_file_path,
            raw_text=raw_text_input or None,
            api_key=api_key_input or None,
        )

        # Clean the extracted values and predict the category if missing.
        normalized, warnings = normalize_expense_record(
            scanned,
            classifier=get_classifier(),
        )

        # Store the draft in `st.session_state` so it stays visible while the user edits the form.
        st.session_state["draft_record"] = normalized
        st.session_state["draft_warnings"] = warnings

    # Step B: Show the editable review form whenever a scanned draft is waiting in session_state.
    if "draft_record" in st.session_state:
        draft = st.session_state["draft_record"]

        # Display any data quality warnings (e.g., missing date or zero amount).
        for warn in st.session_state.get("draft_warnings", []):
            st.warning(warn)

        # Group input boxes inside `st.form` so the page only submits when a button is clicked.
        with st.form("review_receipt_form"):
            edited_customer = st.text_input(
                "customer_id", value=str(draft.get("customer_id", "unknown"))
            )
            edited_date = st.text_input(
                "transaction_date", value=str(draft.get("transaction_date") or "")
            )
            edited_amount = st.text_input(
                "amount", value=str(draft.get("amount") or "")
            )
            edited_merchant = st.text_input(
                "merchant_name", value=str(draft.get("merchant_name", "unknown"))
            )
            edited_category = st.text_input(
                "category", value=str(draft.get("category", "miscellaneous"))
            )

            c1, c2 = st.columns(2)
            approve_clicked = c1.form_submit_button("Approve & Save to CSV")
            discard_clicked = c2.form_submit_button("Discard")

        # If approved, apply user edits, append the row to `expenses_clean.csv`, and refresh data.
        if approve_clicked:
            final_record = apply_manual_corrections(
                draft,
                {
                    "customer_id": edited_customer,
                    "transaction_date": edited_date,
                    "amount": edited_amount,
                    "merchant_name": edited_merchant,
                    "category": edited_category,
                },
            )
            save_info = append_record_to_csv(final_record, csv_path=CLEAN_CSV_PATH)

            # Clear the cached CSV data so the other tabs immediately show the new transaction.
            load_expenses.clear()
            del st.session_state["draft_record"]
            st.success(f"Saved transaction to {save_info['saved_to']}")
            st.rerun()

        # If discarded, remove the draft from session state without saving anything.
        if discard_clicked:
            del st.session_state["draft_record"]
            st.info("Draft record discarded.")
            st.rerun()