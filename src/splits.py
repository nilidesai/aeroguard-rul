import numpy as np
import pandas as pd


def split_by_engine(
    df: pd.DataFrame,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split training data into train and validation sets by engine.

    Whole engines go to one side or the other. Rows from one engine are
    strongly correlated, so splitting by row would let the model see the
    same engine in training and validation and overstate its accuracy.

    Returns (train_df, validation_df). The split is reproducible for a
    given seed.
    """
    if "unit_number" not in df.columns:
        raise ValueError("Dataframe must contain a unit_number column.")

    if df.empty:
        raise ValueError("Dataframe cannot be empty.")

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    engine_ids = np.sort(df["unit_number"].unique())

    if len(engine_ids) < 2:
        raise ValueError("At least two engines are required to split.")

    validation_count = int(round(len(engine_ids) * validation_fraction))
    validation_count = min(max(validation_count, 1), len(engine_ids) - 1)

    rng = np.random.default_rng(seed)
    validation_ids = rng.choice(
        engine_ids, size=validation_count, replace=False
    )

    is_validation = df["unit_number"].isin(validation_ids)

    return df[~is_validation].copy(), df[is_validation].copy()