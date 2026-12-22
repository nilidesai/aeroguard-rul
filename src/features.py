import pandas as pd

from src.sensor_screening import SENSOR_COLUMNS


def select_feature_columns(
    df: pd.DataFrame,
    sensor_columns: list[str] | None = None,
    constant_tolerance: float = 1e-9,
) -> list[str]:
    """Return the sensors that actually vary in the given data.

    Call this on training data only, so the choice of features never
    depends on validation or test rows.
    """
    if sensor_columns is None:
        sensor_columns = SENSOR_COLUMNS

    missing = set(sensor_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Dataframe cannot be empty.")

    if constant_tolerance < 0:
        raise ValueError("constant_tolerance cannot be negative.")

    std = df[sensor_columns].std()
    kept = [col for col in sensor_columns if std[col] > constant_tolerance]

    if not kept:
        raise ValueError("No varying sensors found.")

    return kept


def last_cycle_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep each engine's final recorded cycle, one row per engine.

    The C-MAPSS test files stop every engine at some cycle before
    failure, and the official score uses only that last cycle.
    """
    required_columns = {"unit_number", "cycle"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Dataframe cannot be empty.")

    df = df.reset_index(drop=True)
    last_index = df.groupby("unit_number")["cycle"].idxmax()

    return (
        df.loc[last_index]
        .sort_values("unit_number")
        .reset_index(drop=True)
    )


def attach_test_rul(
    test_last_df: pd.DataFrame,
    rul_df: pd.DataFrame,
    cap: int = 125,
) -> pd.DataFrame:
    """Add true RUL and capped true RUL to last-cycle test rows."""
    if "unit_number" not in test_last_df.columns:
        raise ValueError("test_last_df must contain a unit_number column.")

    if not {"unit_number", "RUL"} <= set(rul_df.columns):
        raise ValueError("rul_df must contain unit_number and RUL columns.")

    if "RUL" in test_last_df.columns:
        raise ValueError("test_last_df already contains an RUL column.")

    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        raise ValueError("cap must be a positive integer.")

    if test_last_df["unit_number"].duplicated().any():
        raise ValueError("test_last_df must have one row per engine.")

    if set(test_last_df["unit_number"]) != set(rul_df["unit_number"]):
        raise ValueError("Test engines and RUL labels do not match.")

    result = test_last_df.merge(
        rul_df[["unit_number", "RUL"]],
        on="unit_number",
        how="left",
        validate="one_to_one",
    )
    result["RUL_capped"] = result["RUL"].clip(upper=cap)

    return result