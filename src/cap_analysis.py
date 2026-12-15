import pandas as pd


def summarize_rul_cap_impact(
    df: pd.DataFrame,
    cap: int = 125,
) -> dict:
    """Measure how an upper RUL cap changes training targets."""

    required_columns = {"unit_number", "RUL"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError("Dataframe cannot be empty.")

    if df["RUL"].isna().any():
        raise ValueError("RUL column cannot contain missing values.")

    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        raise ValueError("cap must be a positive integer.")

    uncapped = df["RUL"]
    capped = uncapped.clip(upper=cap)
    affected = uncapped > cap

    return {
        "cap": cap,
        "engine_count": df["unit_number"].nunique(),
        "record_count": len(df),
        "capped_record_count": int(affected.sum()),
        "capped_record_percentage": affected.mean() * 100,
        "affected_engine_count": df.loc[
            affected, "unit_number"
        ].nunique(),
        "uncapped_mean": uncapped.mean(),
        "capped_mean": capped.mean(),
        "uncapped_median": uncapped.median(),
        "capped_median": capped.median(),
        "total_rul_cycles_removed": (uncapped - capped).sum(),
    }
