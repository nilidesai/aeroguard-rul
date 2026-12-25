import argparse
from pathlib import Path

import pandas as pd

from src.baseline import evaluate_baselines, prepare_data
from src.data_loader import SUBSETS, load_subset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "extracted"
ASSETS_DIR = PROJECT_ROOT / "assets"

# FD002 and FD004 mix six operating conditions, so sensors are
# standardized within each condition (fit on training engines only).
MULTI_CONDITION_SUBSETS = {"FD002", "FD004"}


def output_suffix(args) -> str:
    """File-name suffix so history runs never overwrite the baseline files."""
    if args.history_window is None:
        return args.subset

    return f"{args.subset}_window{args.history_window}"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and score the baseline RUL models."
    )
    parser.add_argument(
        "--subset", default="FD001", choices=sorted(SUBSETS)
    )
    parser.add_argument("--cap", type=int, default=125)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--history-window", type=int, default=None,
        help="Add trailing mean and change features over this many cycles.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    train_df, test_df, rul_df = load_subset(DATA_DIR, args.subset)

    data = prepare_data(
        train_df,
        test_df,
        rul_df,
        cap=args.cap,
        seed=args.seed,
        normalize_conditions=args.subset in MULTI_CONDITION_SUBSETS,
        history_window=args.history_window,
    )

    results = evaluate_baselines(data, cap=args.cap, seed=args.seed)
    results.insert(0, "subset", args.subset)
    results.insert(1, "history_window", args.history_window)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = ASSETS_DIR / f"baseline_results_{output_suffix(args)}.csv"
    results.to_csv(output_path, index=False)

    pd.set_option("display.width", 200)
    print(f"\n{args.subset}: {len(data.features)} features, cap {args.cap}")
    print(f"Features: {', '.join(data.features)}")
    print(
        f"Training engines: {data.train['unit_number'].nunique()}, "
        f"validation engines: {data.validation['unit_number'].nunique()}, "
        f"test engines: {len(data.test_last)}\n"
    )
    print(results.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()