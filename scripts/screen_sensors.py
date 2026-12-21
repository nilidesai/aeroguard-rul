from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import SUBSETS, load_train_data
from src.operating_conditions import ConditionScaler
from src.sensor_screening import SENSOR_COLUMNS, screen_sensors
from src.target_engineering import add_rul_targets


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "extracted"
ASSETS_DIR = PROJECT_ROOT / "assets"

# FD002 and FD004 mix six operating conditions, which swing raw sensor
# values far more than degradation does. They are standardized within
# each condition before screening. FD001 and FD003 use raw values.
MULTI_CONDITION_SUBSETS = {"FD002", "FD004"}
RUL_CAP = 125
TOP_N = 5


def main():
    results = {}
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    for subset in sorted(SUBSETS):
        train_df = load_train_data(DATA_DIR, subset)
        train_df = add_rul_targets(train_df, cap=RUL_CAP)

        normalized = subset in MULTI_CONDITION_SUBSETS

        if normalized:
            scaler = ConditionScaler(SENSOR_COLUMNS)
            train_df = scaler.fit_transform(train_df)

        screening = screen_sensors(train_df)
        results[subset] = screening

        csv_path = ASSETS_DIR / f"sensor_screening_{subset}.csv"
        screening.to_csv(csv_path, index=False)

        constant = screening.loc[screening["is_constant"], "sensor"]
        top = (
            screening[~screening["is_constant"]]
            .sort_values("abs_engine_trend", ascending=False)
            .head(TOP_N)
        )

        label = " (per-condition normalized)" if normalized else ""
        print(f"\n{subset}{label}")
        print(f"  Constant sensors ({len(constant)}): {', '.join(constant)}")
        print(f"  Top {TOP_N} sensors by within-engine trend:")
        print(
            top[["sensor", "engine_trend", "rul_spearman"]]
            .to_string(index=False)
        )
        print(f"  Saved: {csv_path}")

    fig, axes = plt.subplots(
        nrows=2, ncols=2, figsize=(14, 9), sharex=True, sharey=True
    )

    for ax, subset in zip(axes.flat, sorted(SUBSETS)):
        screening = results[subset].copy()
        screening["plot_value"] = screening["abs_engine_trend"].fillna(0.0)
        colors = [
            "lightgray" if is_const else "tab:blue"
            for is_const in screening["is_constant"]
        ]
        ax.bar(screening["sensor"], screening["plot_value"], color=colors)

        suffix = ", normalized" if subset in MULTI_CONDITION_SUBSETS else ""
        ax.set_title(f"{subset}{suffix}")
        ax.set_ylabel("|mean Spearman vs cycle|")
        ax.set_ylim(0, 1)
        ax.grid(True, axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=90)

    fig.suptitle(
        "Within-engine monotonic trend of each sensor (gray = constant)"
    )
    fig.tight_layout()

    chart_path = ASSETS_DIR / "sensor_screening.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nChart saved to: {chart_path}")


if __name__ == "__main__":
    main()