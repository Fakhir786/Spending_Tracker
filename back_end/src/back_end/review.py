"""Human-in-the-loop review and CSV saving helpers for expense records.

This module lets a reviewer inspect normalized/scanned expense fields, apply manual
edits if anything looks off, approve or discard the record, and append approved
rows into `expenses_clean.csv`.
"""

from pathlib import Path
from typing import Any, Callable
import pandas as pd


# Resolve F:\FAKHIR\Projects\Spending_Tracker from back_end\src\back_end\review.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = PROJECT_ROOT / "back_end"
DEFAULT_LEDGER_CSV_PATH = BACKEND_ROOT / "data" / "processed" / "expenses_clean.csv"

# Final column order expected in the cleaned expenses ledger CSV.
LEDGER_COLUMNS = [
    "transaction_id",
    "customer_id",
    "transaction_date",
    "amount",
    "currency",
    "payment_method",
    "merchant_name",
    "item_description",
    "category",
    "is_miscellaneous",
    "miscellaneous_risk_score",
    "customer_monthly_income",
]

# Fields a user is allowed to edit manually during review.
EDITABLE_FIELDS = [
    "transaction_id",
    "customer_id",
    "transaction_date",
    "amount",
    "currency",
    "payment_method",
    "merchant_name",
    "item_description",
    "category",
    "customer_monthly_income",
]


def _sync_misc_flags(record: dict[str, Any]) -> dict[str, Any]:
    """Keep `is_miscellaneous` and `miscellaneous_risk_score` aligned with `category`.

    Args:
        record: Expense record dictionary.

    Returns:
        Updated copy of `record` with synchronized miscellaneous flags.
    """
    updated = dict(record)
    cat = str(updated.get("category", "")).strip().lower()
    is_misc = cat == "miscellaneous"
    updated["is_miscellaneous"] = is_misc
    if updated.get("miscellaneous_risk_score") is None:
        updated["miscellaneous_risk_score"] = 0.8 if is_misc else 0.1
    return updated


def format_record_for_review(
    record: dict[str, Any], warnings: list[str] | None = None
) -> str:
    """Format a single expense record and any warnings for text/CLI display.

    Args:
        record: Normalized expense record dictionary.
        warnings: Optional list of validation warnings.

    Returns:
        Human-readable multi-line preview string.
    """
    warn_list = warnings if warnings is not None else list(record.get("warnings", []))
    lines = [
        "--- Expense Record Preview ---",
        f"  transaction_id        : {record.get('transaction_id', '')}",
        f"  customer_id           : {record.get('customer_id', 'unknown')}",
        f"  transaction_date      : {record.get('transaction_date', '')}",
        f"  amount                : {record.get('amount', '')} {record.get('currency', 'PKR')}",
        f"  payment_method        : {record.get('payment_method', 'unknown')}",
        f"  merchant_name         : {record.get('merchant_name', 'unknown')}",
        f"  item_description      : {record.get('item_description', 'unknown')}",
        f"  category              : {record.get('category', 'unknown')} (predicted={record.get('category_predicted', False)})",
        f"  customer_monthly_inc  : {record.get('customer_monthly_income', 0.0)}",
    ]
    if warn_list:
        lines.append("  warnings              :")
        for item in warn_list:
            lines.append(f"    - {item}")
    else:
        lines.append("  warnings              : none")
    return "\n".join(lines)


def apply_manual_corrections(
    record: dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply manual field edits to an expense record before saving.

    Args:
        record: Existing record dictionary.
        overrides: Optional mapping of editable field names to new values.

    Returns:
        Updated record dictionary with synchronized miscellaneous flags.
    """
    updated = dict(record)
    if not overrides:
        return _sync_misc_flags(updated)

    for key, val in overrides.items():
        if key not in EDITABLE_FIELDS or val is None:
            continue
        if key in {"amount", "customer_monthly_income"}:
            # Convert numeric edits to float when non-empty; handle blank safely.
            text_val = str(val).strip()
            updated[key] = float(text_val) if text_val != "" else 0.0
        elif key == "category":
            updated["category"] = "_".join(str(val).strip().lower().split())
            updated["category_predicted"] = False
        else:
            updated[key] = val

    return _sync_misc_flags(updated)


def review_record(
    record: dict[str, Any],
    warnings: list[str] | None = None,
    overrides: dict[str, Any] | None = None,
    approve: bool | None = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> dict[str, Any] | None:
    """Review a record programmatically or interactively via CLI prompts.

    Args:
        record: Normalized expense record dictionary.
        warnings: Optional list of warnings to display.
        overrides: Optional pre-supplied field corrections.
        approve: True to approve immediately, False to discard, None for CLI prompt.
        input_fn: Prompt reader function (injectable for tests).
        print_fn: Output writer function (injectable for tests).

    Returns:
        Approved record dictionary, or None if discarded.
    """
    current = _sync_misc_flags(record)
    if overrides:
        current = apply_manual_corrections(current, overrides)

    if approve is False:
        print_fn("Record discarded by reviewer.")
        return None
    if approve is True:
        return current

    while True:
        print_fn(format_record_for_review(current, warnings))
        choice = input_fn("[a]pprove, [e]dit field, or [d]iscard? ").strip().lower()
        if choice in {"a", "approve", ""}:
            return current
        if choice in {"d", "discard"}:
            print_fn("Record discarded.")
            return None
        if choice in {"e", "edit"}:
            print_fn("Editable fields: " + ", ".join(EDITABLE_FIELDS))
            field = input_fn("Field name to edit: ").strip()
            if field not in EDITABLE_FIELDS:
                print_fn(f"Invalid field '{field}'. Try again.")
                continue
            new_val = input_fn(f"New value for '{field}': ").strip()
            current = apply_manual_corrections(current, {field: new_val})
        else:
            print_fn("Enter 'a', 'e', or 'd'.")


def append_record_to_csv(
    record: dict[str, Any],
    csv_path: str | Path = DEFAULT_LEDGER_CSV_PATH,
) -> dict[str, Any]:
    """Append an approved expense record to the target CSV aligned to its columns.

    Args:
        record: Approved expense record dictionary.
        csv_path: Destination CSV path (defaults to `expenses_clean.csv`).

    Returns:
        Summary dictionary of the saved row.
    """
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    synced = _sync_misc_flags(record)
    row_data = {col: synced.get(col, pd.NA) for col in LEDGER_COLUMNS}
    row_df = pd.DataFrame([row_data], columns=LEDGER_COLUMNS)

    if target.exists() and target.stat().st_size > 0:
        # Match existing CSV column order so appended rows line up cleanly.
        existing_cols = list(pd.read_csv(target, nrows=0).columns)
        aligned_cols = existing_cols if existing_cols else LEDGER_COLUMNS
        for col in aligned_cols:
            if col not in row_df.columns:
                row_df[col] = pd.NA
        row_df = row_df[aligned_cols]
        row_df.to_csv(target, mode="a", header=False, index=False)
    else:
        row_df.to_csv(target, mode="w", header=True, index=False)

    return {
        "saved_to": str(target),
        "transaction_id": row_data["transaction_id"],
        "category": row_data["category"],
        "amount": row_data["amount"],
    }