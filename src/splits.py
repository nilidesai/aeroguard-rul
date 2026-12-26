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


def sample_truncation_points(
    df: pd.DataFrame,
    n_cuts: int = 5,
    min_cycle: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Pick random cut cycles per engine, as if each engine stopped there.

    The official test set shows each engine only up to some cycle before
    failure and scores that last row. Scoring every row of a validation
    engine is easier than that, because most rows come from early life.
    This keeps n_cuts rows per engine, drawn without replacement from
    cycles min_cycle to (last cycle - 1), so the true RUL is at least 1.

    Features that look only backwards (trailing windows) have the same
    values on a truncated engine as on the full one, so selecting rows
    from already-computed features is equivalent to truncating first.
    Rows from one engine are correlated, so extra cuts reduce noise
    less than extra engines would.
    """
    required_columns = {"unit_number", "cycle"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Dataframe cannot be empty.")

    for name, value in (("n_cuts", n_cuts), ("min_cycle", min_cycle)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    rng = np.random.default_rng(seed)
    chosen = []

    for unit, group in df.groupby("unit_number", sort=True):
        last_cycle = group["cycle"].max()
        candidates = group.loc[
            (group["cycle"] >= min_cycle) & (group["cycle"] < last_cycle)
        ]

        if candidates.empty:
            raise ValueError(
                f"Engine {unit} has no cycle between {min_cycle} and "
                f"its last cycle minus one."
            )

        picks = rng.choice(
            len(candidates),
            size=min(n_cuts, len(candidates)),
            replace=False,
        )
        chosen.append(candidates.iloc[np.sort(picks)])

    return pd.concat(chosen).reset_index(drop=True)