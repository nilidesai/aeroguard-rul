import numpy as np
import pandas as pd

SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]


def screen_sensors(
    df: pd.DataFrame,
    sensor_columns: list[str] | None = None,
    constant_tolerance: float = 1e-9,
) -> pd.DataFrame:
    """Summarize each sensor's variability and trend for a training set.

    Intended for single-operating-condition subsets (FD001, FD003), where
    raw sensor variation is not dominated by changing operating conditions.

    Returns one row per sensor with:
      - std: standard deviation over all rows
      - is_constant: True if std is at or below constant_tolerance
      - engine_trend: mean over engines of the Spearman correlation
        between the sensor and the cycle number (sign shows direction)
      - abs_engine_trend: absolute value of engine_trend
      - rul_spearman: Spearman correlation with RUL_capped over all rows
    """
    if sensor_columns is None:
        sensor_columns = SENSOR_COLUMNS

    required = {"unit_number", "cycle", "RUL_capped", *sensor_columns}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Dataframe cannot be empty.")

    if constant_tolerance < 0:
        raise ValueError("constant_tolerance cannot be negative.")

    std = df[sensor_columns].std()

    # Spearman correlation is computed as Pearson correlation of ranks,
    # which avoids a SciPy dependency. Constant sensors give NaN.
    with np.errstate(divide="ignore", invalid="ignore"):
        per_engine_trend = pd.DataFrame(
            {
                engine_id: group[sensor_columns].rank().corrwith(
                    group["cycle"].rank()
                )
                for engine_id, group in df.groupby("unit_number")
            }
        ).T
        engine_trend = per_engine_trend.mean()

        rul_spearman = df[sensor_columns].rank().corrwith(
            df["RUL_capped"].rank()
        )

    result = pd.DataFrame(
        {
            "sensor": sensor_columns,
            "std": std.to_numpy(),
            "is_constant": (std <= constant_tolerance).to_numpy(),
            "engine_trend": engine_trend.to_numpy(),
            "abs_engine_trend": np.abs(engine_trend.to_numpy()),
            "rul_spearman": rul_spearman.to_numpy(),
        }
    )

    return result