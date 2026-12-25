import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.baseline import collect_test_predictions, prepare_data
from src.data_loader import SUBSETS, load_subset
from src.error_analysis import summarize_errors_by_model, top_penalty_engines


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "extracted"
ASSETS_DIR = PROJECT_ROOT / "assets"

# FD002 and FD004 mix six operating conditions, so sensors are
# standardized within each condition (fit on training engines only).
MULTI_CONDITION_SUBSETS = {"FD002", "FD004"}

# The mean baseline predicts a constant, so it says little about error
# direction. The chart compares the two real models.
CHART_MODELS = ["ridge", "hist_gradient_boosting"]


def output_suffix(args) -> str:
    """File-name suffix so history runs never overwrite the baseline files."""
    if args.history_window is None:
        return args.subset

    return f"{args.subset}_window{args.history_window}"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze the direction of baseline test errors."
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
    parser.add_argument(
        "--top", type=int, default=5,
        help="Engines listed per model in the worst-engine table.",
    )
    return parser.parse_args()


def plot_errors(predictions, subset, cap, output_path):
    """Left: signed error histograms. Right: predicted vs true RUL."""
    fig, (ax_hist, ax_scatter) = plt.subplots(1, 2, figsize=(12, 5))

    for model in CHART_MODELS:
        group = predictions[predictions["model"] == model]
        if group.empty:
            continue

        errors = group["predicted_rul"] - group["true_rul"]
        ax_hist.hist(errors, bins=25, alpha=0.55, label=model)
        ax_scatter.scatter(
            group["true_rul"], group["predicted_rul"], s=14, alpha=0.6,
            label=model,
        )

    ax_hist.axvline(0, color="black", linewidth=1)
    ax_hist.set_xlabel("Predicted - true RUL (positive = late prediction)")
    ax_hist.set_ylabel("Number of test engines")
    ax_hist.set_title(f"{subset}: signed test error")
    ax_hist.legend()

    ax_scatter.plot([0, cap], [0, cap], color="black", linewidth=1,
                    label="perfect")
    ax_scatter.set_xlabel("True RUL (raw)")
    ax_scatter.set_ylabel("Predicted RUL")
    ax_scatter.set_title(f"{subset}: predicted vs true")
    ax_scatter.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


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

    predictions = collect_test_predictions(
        data, cap=args.cap, seed=args.seed
    )
    summary = summarize_errors_by_model(predictions)
    summary.insert(0, "subset", args.subset)

    worst = top_penalty_engines(predictions, top_n=args.top)
    worst.insert(0, "subset", args.subset)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = ASSETS_DIR / f"baseline_error_analysis_{output_suffix(args)}.csv"
    png_path = ASSETS_DIR / f"baseline_error_analysis_{output_suffix(args)}.png"
    worst_path = ASSETS_DIR / f"baseline_worst_engines_{output_suffix(args)}.csv"

    summary.to_csv(csv_path, index=False)
    worst.to_csv(worst_path, index=False)
    plot_errors(predictions, args.subset, args.cap, png_path)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print(f"\n{args.subset}: test error direction (positive = late)\n")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n{args.subset}: engines with the largest NASA penalty (raw truth)\n")
    print(worst.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nSaved table to: {csv_path}")
    print(f"Saved worst engines to: {worst_path}")
    print(f"Saved chart to: {png_path}")


if __name__ == "__main__":
    main()