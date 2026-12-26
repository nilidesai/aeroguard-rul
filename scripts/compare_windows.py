import argparse
from pathlib import Path

import pandas as pd

from src.comparison import (
    run_window_comparison,
    select_window_per_seed,
    summarize_comparison,
)
from src.data_loader import SUBSETS, load_subset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "extracted"
ASSETS_DIR = PROJECT_ROOT / "assets"

# FD002 and FD004 mix six operating conditions, so sensors are
# standardized within each condition (fit on training engines only).
MULTI_CONDITION_SUBSETS = {"FD002", "FD004"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare history-window sizes across several validation splits."
        )
    )
    parser.add_argument(
        "--subset", default="FD001", choices=sorted(SUBSETS)
    )
    parser.add_argument(
        "--windows", type=int, nargs="+", default=[0, 5, 15, 30, 50],
        help="History windows to compare. 0 means no history features.",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
        help="Seeds, each giving a different validation split.",
    )
    parser.add_argument("--cap", type=int, default=125)
    return parser.parse_args()


def main():
    args = parse_args()

    train_df, test_df, rul_df = load_subset(DATA_DIR, args.subset)

    results = run_window_comparison(
        train_df,
        test_df,
        rul_df,
        windows=args.windows,
        seeds=args.seeds,
        cap=args.cap,
        normalize_conditions=args.subset in MULTI_CONDITION_SUBSETS,
    )
    summary = summarize_comparison(results)
    chosen = select_window_per_seed(results)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(
        ASSETS_DIR / f"window_comparison_{args.subset}.csv", index=False
    )
    summary.to_csv(
        ASSETS_DIR / f"window_comparison_summary_{args.subset}.csv",
        index=False,
    )
    chosen.to_csv(
        ASSETS_DIR / f"window_selection_{args.subset}.csv", index=False
    )

    pd.set_option("display.width", 200)
    fmt = lambda v: f"{v:.2f}"
    show = summary[
        (summary["model"] != "mean")
        & summary["split"].isin(["validation_truncated", "test_raw_truth"])
    ]

    print(
        f"\n{args.subset}: seeds {args.seeds}, windows {args.windows} "
        f"(0 = no history)\n"
    )
    print(show.to_string(index=False, float_format=fmt))
    print("\nWindow chosen on truncated validation, separately per seed:\n")
    print(chosen.to_string(index=False, float_format=fmt))
    print(
        "\nHow often each window was chosen, and the test RMSE it gave:\n"
    )
    print(
        chosen.groupby(["model", "history_window"])
        .agg(times_chosen=("seed", "count"), mean_test_rmse=("rmse_test", "mean"))
        .to_string(float_format=fmt)
    )
    print(f"\nSaved tables to: {ASSETS_DIR}")


if __name__ == "__main__":
    main()