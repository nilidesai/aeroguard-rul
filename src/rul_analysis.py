import pandas as pd


def summarize_rul_distribution(
    df: pd.DataFrame,
    subset: str,
) -> dict:
    """Calculate descriptive statistics for uncapped RUL observations."""

    if "RUL" not in df.columns:
        raise ValueError("Dataframe must contain an RUL column.")

    if df.empty:
        raise ValueError("Dataframe cannot be empty.")

    if df["RUL"].isna().any():
        raise ValueError("RUL column cannot contain missing values.")

    rul = df["RUL"]

    return {
        "subset": subset,
        "engine_count": df["unit_number"].nunique(),
        "record_count": len(df),
        "min_rul": rul.min(),
        "max_rul": rul.max(),
        "mean_rul": rul.mean(),
        "median_rul": rul.median(),
        "std_rul": rul.std(),
        "p25": rul.quantile(0.25),
        "p75": rul.quantile(0.75),
        "p90": rul.quantile(0.90),
    }
