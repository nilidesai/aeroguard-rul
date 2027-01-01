import argparse
from pathlib import Path

import pandas as pd

from src.comparison import run_feature_ablation, summarize_ablation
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
            "Test whether history features add signal beyond engine age."
        )
    )
    parser.add_argument(
        "--subset", default="FD001", choices=sorted(SUBSETS)
    )
    parser.add_argument("--history-window", type=int, default=100)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
    )
    parser.add_argument("--cap", type=int, default=125)
    return parser.parse_args()


def main():
    args = parse_args()
    window = args.history_window

    configs = {
        "age only": {"feature_mode": "age_only"},
        "single cycle": {},
        "single cycle + age": {"feature_mode": "sensors_age"},
        f"window {window}": {"history_window": window},
        f"window {window} + age": {
            "feature_mode": "sensors_age",
            "history_window": window,
        },
    }

    train_df, test_df, rul_df = load_subset(DATA_DIR, args.subset)

    results = run_feature_ablation(
        train_df,
        test_df,
        rul_df,
        configs,
        seeds=args.seeds,
        cap=args.cap,
        normalize_conditions=args.subset in MULTI_CONDITION_SUBSETS,
    )
    summary = summarize_ablation(results)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.subset}_window{window}"
    results.to_csv(ASSETS_DIR / f"age_ablation_{suffix}.csv", index=False)
    summary.to_csv(
        ASSETS_DIR / f"age_ablation_summary_{suffix}.csv", index=False
    )

    shown = summary[
        (summary["model"] != "mean")
        & summary["split"].isin(["validation_truncated", "test_raw_truth"])
    ]

    pd.set_option("display.width", 200)
    print(
        f"\n{args.subset}, seeds {args.seeds}: does history add signal "
        f"beyond engine age?\n"
    )
    print(shown.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nSaved tables to: {ASSETS_DIR}")


if __name__ == "__main__":
    main()