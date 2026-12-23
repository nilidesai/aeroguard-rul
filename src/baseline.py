from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import (
    attach_test_rul,
    last_cycle_rows,
    select_feature_columns,
)
from src.metrics import nasa_score, rmse
from src.operating_conditions import ConditionScaler
from src.sensor_screening import SENSOR_COLUMNS
from src.splits import split_by_engine
from src.target_engineering import add_rul_targets


@dataclass
class PreparedData:
    """Frames and feature list ready for model fitting."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test_last: pd.DataFrame
    features: list[str]


def prepare_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rul_df: pd.DataFrame,
    cap: int = 125,
    validation_fraction: float = 0.2,
    seed: int = 42,
    normalize_conditions: bool = False,
) -> PreparedData:
    """Build train, validation and last-cycle test frames for one subset.

    Everything learned from data (the split, the per-condition scaler,
    the feature list) is learned from the training part only.
    """
    labeled = add_rul_targets(train_df, cap=cap)
    fit_df, validation_df = split_by_engine(
        labeled, validation_fraction=validation_fraction, seed=seed
    )
    test_last = attach_test_rul(last_cycle_rows(test_df), rul_df, cap=cap)

    if normalize_conditions:
        scaler = ConditionScaler(SENSOR_COLUMNS).fit(fit_df)
        fit_df = scaler.transform(fit_df)
        validation_df = scaler.transform(validation_df)
        test_last = scaler.transform(test_last)

    features = select_feature_columns(fit_df)

    return PreparedData(
        train=fit_df,
        validation=validation_df,
        test_last=test_last,
        features=features,
    )


def make_baseline_models(seed: int = 42) -> dict:
    """The three baselines, from a no-skill floor to a stronger model."""
    return {
        "mean": DummyRegressor(strategy="mean"),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            random_state=seed
        ),
    }


def score_predictions(y_true, y_pred) -> dict:
    """RMSE and NASA score, as a sum and as a per-row mean."""
    true = np.asarray(y_true, dtype=float)
    total = nasa_score(true, y_pred)

    return {
        "n": len(true),
        "rmse": rmse(true, y_pred),
        "nasa_score_sum": total,
        "nasa_score_mean": total / len(true),
    }


def evaluate_baselines(
    data: PreparedData,
    cap: int = 125,
    seed: int = 42,
) -> pd.DataFrame:
    """Fit each baseline on the training rows and score it three ways.

    Splits reported:
      - validation: every row of the held-out training engines, scored
        against capped RUL (easier than the real test, see README).
      - test_capped_truth: last cycle of each test engine, true RUL
        clipped at the cap.
      - test_raw_truth: the same predictions against the unclipped true
        RUL, which is how the official labels are given.
    """
    x_train = data.train[data.features]
    y_train = data.train["RUL_capped"]

    rows = []

    for name, model in make_baseline_models(seed).items():
        model.fit(x_train, y_train)

        def predict(frame):
            return np.clip(model.predict(frame[data.features]), 0, cap)

        evaluations = {
            "validation": (
                data.validation["RUL_capped"],
                predict(data.validation),
            ),
            "test_capped_truth": (
                data.test_last["RUL_capped"],
                predict(data.test_last),
            ),
            "test_raw_truth": (
                data.test_last["RUL"],
                predict(data.test_last),
            ),
        }

        for split, (truth, prediction) in evaluations.items():
            rows.append(
                {"model": name, "split": split}
                | score_predictions(truth, prediction)
            )

    return pd.DataFrame(rows)