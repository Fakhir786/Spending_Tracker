from pathlib import Path
import sys


# Resolve back_end root and add back_end/src to sys.path for module imports
BACKEND_ROOT = Path(__file__).resolve().parent
SRC_DIR = BACKEND_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from back_end.analytics import run_analytics
from back_end.charts import run_bar_chart_selection
from back_end.data_cleaner import clean_csv_file
from back_end.eda import run_eda


def main() -> None:
    """Run core backend steps in sequence to verify data, analytics, and charts."""
    print("1. Running data cleaner...")
    print(clean_csv_file())

    print("\n2. Running EDA summary...")
    print(run_eda())

    print("\n3. Running spending analytics...")
    print(run_analytics())

    print("\n4. Generating default bar chart...")
    print(run_bar_chart_selection(show=False))


if __name__ == "__main__":
    main()