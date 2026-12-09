
from pathlib import Path

import numpy as np
import pandas as pd


COLUMN_NAMES = [
    "unit_number",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
    *[f"sensor_{i}" for i in range(1, 22)],
]

SUBSETS = {"FD001", "FD002", "FD003", "FD004"}


def _read_data_file(path: Path) -> pd.DataFrame:
    """Read and validate the basic structure of a C-MAPSS data file."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    try:
        df = pd.read_csv(path, sep=r"\s+", header=None)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{path.name} is empty.") from exc

    if df.shape[1] != len(COLUMN_NAMES):
        raise ValueError(
            f"Expected {len(COLUMN_NAMES)} columns, "
            f"but found {df.shape[1]} in {path.name}."
        )

    df.columns = COLUMN_NAMES

    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite values found in {path.name}.")

    return df


def _validate_trajectories(df: pd.DataFrame, name: str) -> None:
    """Validate engine identifiers and cycle ordering."""
    if df.empty:
        raise ValueError(f"{name} contains no records.")

    if (df["unit_number"] <= 0).any():
        raise ValueError(f"{name} contains invalid engine IDs.")

    if (df["cycle"] <= 0).any():
        raise ValueError(f"{name} contains invalid cycle numbers.")

    if not np.equal(df["unit_number"], np.floor(df["unit_number"])).all():
        raise ValueError(f"{name} contains non-integer engine IDs.")

    if not np.equal(df["cycle"], np.floor(df["cycle"])).all():
        raise ValueError(f"{name} contains non-integer cycle numbers.")

    if df.duplicated(["unit_number", "cycle"]).any():
        raise ValueError(f"{name} contains duplicate engine-cycle records.")

    if not df["unit_number"].is_monotonic_increasing:
        raise ValueError(f"{name} has out-of-order engine IDs.")

    cycle_differences = df.groupby("unit_number")["cycle"].diff()

    if (cycle_differences.dropna() <= 0).any():
        raise ValueError(f"{name} has non-increasing engine cycles.")


def load_train_data(data_dir: str | Path, subset: str) -> pd.DataFrame:
    """Load training trajectories for one C-MAPSS subset."""
    _validate_subset(subset)
    path = Path(data_dir) / f"train_{subset}.txt"

    df = _read_data_file(path)
    _validate_trajectories(df, f"Training data {subset}")

    return df


def load_test_data(data_dir: str | Path, subset: str) -> pd.DataFrame:
    """Load test trajectories for one C-MAPSS subset."""
    _validate_subset(subset)
    path = Path(data_dir) / f"test_{subset}.txt"

    df = _read_data_file(path)
    _validate_trajectories(df, f"Test data {subset}")

    return df


def load_test_rul(
    data_dir: str | Path,
    subset: str,
    test_engine_ids: list[int] | None = None,
) -> pd.DataFrame:
    """Load final-cycle RUL labels and associate them with test engines."""
    _validate_subset(subset)
    path = Path(data_dir) / f"RUL_{subset}.txt"

    if not path.is_file():
        raise FileNotFoundError(f"RUL file not found: {path}")

    try:
        rul_df = pd.read_csv(path, sep=r"\s+", header=None)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{path.name} is empty.") from exc

    if rul_df.shape[1] != 1:
        raise ValueError(
            f"Expected 1 RUL column, but found {rul_df.shape[1]} "
            f"in {path.name}."
        )

    rul_values = rul_df.iloc[:, 0]

    if not np.isfinite(rul_values.to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite RUL values found in {path.name}.")

    if (rul_values < 0).any():
        raise ValueError(f"Negative RUL values found in {path.name}.")

    if not np.equal(rul_values, np.floor(rul_values)).all():
        raise ValueError("RUL values must be integers.")

    if test_engine_ids is None:
        raise ValueError("Test engine IDs are required to map RUL labels.")

    if not test_engine_ids:
        raise ValueError("At least one test engine ID is required.")

    engine_ids = sorted(test_engine_ids)

    if len(engine_ids) != len(set(engine_ids)):
        raise ValueError("Test engine IDs must be unique.")

    if any(
        not isinstance(engine_id, (int, np.integer))
        or engine_id <= 0
        for engine_id in engine_ids
    ):
        raise ValueError("Test engine IDs must be positive integers.")

    if len(rul_values) != len(engine_ids):
        raise ValueError(
            f"{path.name} contains {len(rul_values)} labels, "
            f"but test data contains {len(engine_ids)} engines."
        )

    return pd.DataFrame(
        {
            "unit_number": engine_ids,
            "RUL": rul_values.to_numpy(dtype=float),
        }
    )


def load_subset(
    data_dir: str | Path,
    subset: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate train, test, and final-cycle RUL for a subset."""
    train_df = load_train_data(data_dir, subset)
    test_df = load_test_data(data_dir, subset)

    test_engine_ids = test_df["unit_number"].unique().tolist()
    rul_df = load_test_rul(data_dir, subset, test_engine_ids)

    return train_df, test_df, rul_df


def _validate_subset(subset: str) -> None:
    if subset not in SUBSETS:
        raise ValueError(
            f"Unsupported subset {subset!r}. "
            f"Choose one of {sorted(SUBSETS)}."
        )
