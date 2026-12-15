from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import SUBSETS, load_train_data
from src.target_engineering import add_rul_targets
from src.cap_analysis import summarize_rul_cap_impact


DATA_DIR = PROJECT_ROOT / "data" / "raw" / "extracted"
OUTPUT_PATH = PROJECT_ROOT / "assets" / "rul_cap_impact_summary.csv"
RUL_CAP = 125


def main():
    summaries = []

    for subset in sorted(SUBSETS):
        train_df = load_train_data(DATA_DIR, subset)
        train_df = add_rul_targets(train_df, cap=RUL_CAP)

        summary = summarize_rul_cap_impact(
            train_df,
            cap=RUL_CAP,
        )
        summary["subset"] = subset
        summaries.append(summary)

    results = pd.DataFrame(summaries)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print(results.to_string(index=False))
    print(f"\nSaved analysis to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
