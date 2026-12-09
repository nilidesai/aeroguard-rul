
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_subset


DATA_DIR = PROJECT_ROOT / "data" / "raw" / "extracted"
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]


def main():
    print("NASA C-MAPSS Dataset Validation")
    print("=" * 55)

    for subset in SUBSETS:
        train_df, test_df, rul_df = load_subset(DATA_DIR, subset)

        train_engines = train_df["unit_number"].nunique()
        test_engines = test_df["unit_number"].nunique()
        rul_labels = len(rul_df)

        assert test_engines == rul_labels, (
            f"{subset}: test engine count does not match RUL labels"
        )

        assert rul_df["unit_number"].tolist() == sorted(
            test_df["unit_number"].unique().tolist()
        ), f"{subset}: RUL engine mapping mismatch"

        print(f"\n{subset}")
        print(f"  Training rows:  {len(train_df):,}")
        print(f"  Training engines: {train_engines}")
        print(f"  Test rows:      {len(test_df):,}")
        print(f"  Test engines:   {test_engines}")
        print(f"  RUL labels:     {rul_labels}")
        print("  Validation:     PASSED")

    print("\n" + "=" * 55)
    print("All four subsets validated successfully.")


if __name__ == "__main__":
    main()
