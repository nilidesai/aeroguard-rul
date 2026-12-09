
from pathlib import Path
import sys

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_train_data


DATA_DIR = PROJECT_ROOT / "data" / "raw" / "extracted"
OUTPUT_PATH = PROJECT_ROOT / "assets" / "fd001_sensor_trends.png"

SENSORS = ["sensor_9", "sensor_14"]
ENGINE_IDS = [1, 2, 3, 4, 5]


def main():
    # Load the FD001 training dataset.
    df = load_train_data(DATA_DIR, "FD001")

    # Create one subplot for each selected sensor.
    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(11, 8),
        sharex=True,
    )

    # Plot sensor measurements across engine cycles.
    for ax, sensor in zip(axes, SENSORS):
        for engine_id in ENGINE_IDS:
            engine_data = df[df["unit_number"] == engine_id]

            ax.plot(
                engine_data["cycle"],
                engine_data[sensor],
                linewidth=1.5,
                label=f"Engine {engine_id}",
            )

        ax.set_title(f"{sensor} measurements across engine cycles")
        ax.set_ylabel("Sensor reading")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Add the overall chart title.
    fig.suptitle("NASA C-MAPSS FD001: Sensor Trajectories")

    fig.tight_layout()

    # Ensure the output directory exists.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save and close the figure.
    fig.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Chart saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
