import numpy as np
import pandas as pd

SETTING_COLUMNS = ["setting_1", "setting_2", "setting_3"]

# The six C-MAPSS operating conditions, keyed by the rounded settings
# (setting_1, setting_2 * 100, setting_3). Observed values in FD002 and
# FD004 stay within about 0.01 of these centres.
OPERATING_CONDITIONS = {
    (0, 0, 100): 0,
    (10, 25, 100): 1,
    (20, 70, 100): 2,
    (25, 62, 60): 3,
    (35, 84, 100): 4,
    (42, 84, 100): 5,
}


def assign_operating_condition(df: pd.DataFrame) -> pd.Series:
    """Label each row with its operating condition (0 to 5)."""
    missing = set(SETTING_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    keys = zip(
        np.round(df["setting_1"]).astype(int),
        np.round(df["setting_2"] * 100).astype(int),
        np.round(df["setting_3"]).astype(int),
    )
    labels = pd.Series(
        [OPERATING_CONDITIONS.get(key) for key in keys],
        index=df.index,
        dtype="float64",
    )

    if labels.isna().any():
        raise ValueError(
            f"{int(labels.isna().sum())} rows have operating settings "
            "that match no known condition."
        )

    return labels.astype(int)


class ConditionScaler:
    """Standardize sensors separately within each operating condition.

    Fit on training data only, then apply the same statistics to any
    other data, so no information leaks from validation or test sets.
    """

    def __init__(
        self,
        sensor_columns: list[str],
        constant_tolerance: float = 1e-9,
    ):
        self.sensor_columns = list(sensor_columns)
        self.constant_tolerance = constant_tolerance
        self.mean_ = None
        self.std_ = None

    def fit(self, df: pd.DataFrame) -> "ConditionScaler":
        self._check_columns(df)

        if df.empty:
            raise ValueError("Dataframe cannot be empty.")

        condition = assign_operating_condition(df)
        grouped = df[self.sensor_columns].groupby(condition)

        std = grouped.std()
        # Constant (or single-row) groups get a divisor of 1, so they
        # become 0 after centering instead of NaN.
        self.std_ = std.where(std > self.constant_tolerance, 1.0)
        self.mean_ = grouped.mean()

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.mean_ is None:
            raise ValueError("ConditionScaler must be fitted first.")

        self._check_columns(df)
        condition = assign_operating_condition(df)

        unseen = set(condition.unique()) - set(self.mean_.index)

        if unseen:
            raise ValueError(
                f"Conditions {sorted(unseen)} were not present during fit."
            )

        mean = self.mean_.loc[condition].to_numpy()
        std = self.std_.loc[condition].to_numpy()

        result = df.copy()
        result[self.sensor_columns] = (
            df[self.sensor_columns].to_numpy(dtype=float) - mean
        ) / std

        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def _check_columns(self, df: pd.DataFrame) -> None:
        missing = set(self.sensor_columns) - set(df.columns)

        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")