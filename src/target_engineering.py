import pandas as pd

def add_rul_targets(
    train_df: pd.DataFrame,
    cap: int = 125,
) -> pd.DataFrame:
    """Add uncapped and capped RUL targets to training data."""

    required_columns = {"unit_number", "cycle"}
    missing_columns = required_columns - set(train_df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if train_df.empty:
        raise ValueError("Training dataframe cannot be empty.")

    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        raise ValueError("cap must be a positive integer.")

    result = train_df.copy()

    final_cycles = (
        result.groupby("unit_number")["cycle"].transform("max")
    )

    result["RUL"] = final_cycles - result["cycle"]
    result["RUL_capped"] = result["RUL"].clip(upper=cap)

    return result
