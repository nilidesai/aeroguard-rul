from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_train_data, SUBSETS
from src.target_engineering import add_rul_targets
from src.rul_analysis import summarize_rul_distribution


DATA_DIR = PROJECT_ROOT / "data" / "raw" / "extracted"
ASSETS_DIR = PROJECT_ROOT / "assets"

CHART_PATH = ASSETS_DIR / "rul_distribution.png"
SUMMARY_PATH = ASSETS_DIR / "rul_distribution_summary.csv"


def main():
    subset_data = {}
    summaries = []

    # Load each subset and generate uncapped RUL targets.
    for subset in sorted(SUBSETS):
        train_df = load_train_data(DATA_DIR, subset)
        labeled_df = add_rul_targets(train_df)

        subset_data[subset] = labeled_df

        summaries.append(
            summarize_rul_distribution(labeled_df, subset)
        )

    # Save descriptive statistics.
    summary_df = pd.DataFrame(summaries)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(SUMMARY_PATH, index=False)

    # Use common bin boundaries for fair visual comparison.
    max_rul = max(df["RUL"].max() for df in subset_data.values())
    bins = np.linspace(0, max_rul, 41)

    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(12, 9),
        sharex=True,
        sharey=True,
    )

    for ax, (subset, df) in zip(axes.flat, subset_data.items()):
        ax.hist(
            df["RUL"],
            bins=bins,
            density=True,
            edgecolor="black",
            alpha=0.8,
        )
        ax.set_title(subset)
        ax.set_xlabel("Uncapped RUL (cycles)")
        ax.set_ylabel("Probability density")
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="x", labelbottom=True)

    fig.suptitle("NASA C-MAPSS: Uncapped RUL Distributions")
    fig.tight_layout()

    fig.savefig(CHART_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Summary saved to: {SUMMARY_PATH}")
    print(f"Chart saved to: {CHART_PATH}")
    print("\nRUL distribution summary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
