from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import (
    add_history_features,
    attach_test_rul,
    last_cycle_rows,
    select_feature_columns,
)
from src.metrics import nasa_score, rmse
from src.operating_conditions import ConditionScaler
from src.sensor_screening import SENSOR_COLUMNS
from src.splits import sample_truncation_points, split_by_engine
from src.target_engineering import add_rul_targets


FEATURE_MODES = {"sensors", "sensors_age", "age_only"}


@dataclass
class PreparedData:
    """Frames and feature list ready for model fitting."""

    train: pd.DataFrame
    validation: pd.DataFrame
    validation_truncated: pd.DataFrame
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
    history_window: int | None = None,
    validation_cuts: int = 5,
    min_cut_cycle: int = 30,
    feature_mode: str = "sensors",
) -> PreparedData:
    """Build train, validation and last-cycle test frames for one subset.

    Everything learned from data (the split, the per-condition scaler,
    the feature list) is learned from the training part only.

    With history_window set, each varying sensor also gets a trailing mean
    and a trailing change over that many cycles. These are computed on
    each engine's full trajectory, after normalization and before the test
    set is cut down to its last cycle, so the test rows see their history.

    validation_truncated mimics the test set: validation_cuts random cut
    points per validation engine, each scored at its cut cycle only.

    feature_mode picks the model inputs:
      - "sensors": the varying sensors (plus history features if asked).
      - "sensors_age": the same, plus the engine's current cycle count.
      - "age_only": the cycle count alone, with no sensors at all. This
        shows how much of the accuracy is explained by age by itself.
    """
    if feature_mode not in FEATURE_MODES:
        raise ValueError(
            f"feature_mode must be one of {sorted(FEATURE_MODES)}."
        )

    if feature_mode == "age_only" and history_window is not None:
        raise ValueError("history_window cannot be used with age_only.")

    labeled = add_rul_targets(train_df, cap=cap)
    fit_df, validation_df = split_by_engine(
        labeled, validation_fraction=validation_fraction, seed=seed
    )
    test_full = test_df

    if normalize_conditions:
        scaler = ConditionScaler(SENSOR_COLUMNS).fit(fit_df)
        fit_df = scaler.transform(fit_df)
        validation_df = scaler.transform(validation_df)
        test_full = scaler.transform(test_full)

    features = select_feature_columns(fit_df)

    if history_window is not None:
        sensors = features
        fit_df = add_history_features(fit_df, sensors, history_window)
        validation_df = add_history_features(
            validation_df, sensors, history_window
        )
        test_full = add_history_features(test_full, sensors, history_window)
        features = features + [
            f"{sensor}_{kind}{history_window}"
            for sensor in sensors
            for kind in ("mean", "delta")
        ]

    if feature_mode == "sensors_age":
        features = features + ["cycle"]
    elif feature_mode == "age_only":
        features = ["cycle"]

    test_last = attach_test_rul(last_cycle_rows(test_full), rul_df, cap=cap)
    validation_truncated = sample_truncation_points(
        validation_df,
        n_cuts=validation_cuts,
        min_cycle=min_cut_cycle,
        seed=seed,
    )

    return PreparedData(
        train=fit_df,
        validation=validation_df,
        validation_truncated=validation_truncated,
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


def fit_predict_baselines(
    data: PreparedData,
    cap: int = 125,
    seed: int = 42,
) -> dict:
    """Fit each baseline and return its clipped predictions.

    Returns {model name: {"validation": array, "test": array}}.
    Predictions are clipped to 0 and the cap, because negative RUL is
    impossible and the models were trained on capped targets.
    """
    x_train = data.train[data.features]
    y_train = data.train["RUL_capped"]

    predictions = {}

    for name, model in make_baseline_models(seed).items():
        model.fit(x_train, y_train)

        predictions[name] = {
            "validation": np.clip(
                model.predict(data.validation[data.features]), 0, cap
            ),
            "validation_truncated": np.clip(
                model.predict(data.validation_truncated[data.features]),
                0,
                cap,
            ),
            "test": np.clip(
                model.predict(data.test_last[data.features]), 0, cap
            ),
        }

    return predictions


def collect_test_predictions(
    data: PreparedData,
    cap: int = 125,
    seed: int = 42,
) -> pd.DataFrame:
    """One row per model and test engine, with truth and prediction."""
    predictions = fit_predict_baselines(data, cap=cap, seed=seed)

    frames = [
        pd.DataFrame(
            {
                "model": name,
                "unit_number": data.test_last["unit_number"].to_numpy(),
                "true_rul": data.test_last["RUL"].to_numpy(),
                "true_rul_capped": data.test_last["RUL_capped"].to_numpy(),
                "predicted_rul": preds["test"],
            }
        )
        for name, preds in predictions.items()
    ]

    return pd.concat(frames, ignore_index=True)


def evaluate_baselines(
    data: PreparedData,
    cap: int = 125,
    seed: int = 42,
) -> pd.DataFrame:
    """Fit each baseline on the training rows and score it four ways.

    Splits reported:
      - validation: every row of the held-out training engines, scored
        against capped RUL (easier than the real test, see README).
      - validation_truncated: random cut points of the held-out engines,
        scored at the cut cycle only, against capped RUL. This mimics how
        the test set is built and is used to choose settings.
      - test_capped_truth: last cycle of each test engine, true RUL
        clipped at the cap.
      - test_raw_truth: the same predictions against the unclipped true
        RUL, which is how the official labels are given.
    """
    predictions = fit_predict_baselines(data, cap=cap, seed=seed)

    rows = []

    for name, preds in predictions.items():
        evaluations = {
            "validation": (data.validation["RUL_capped"], preds["validation"]),
            "validation_truncated": (
                data.validation_truncated["RUL_capped"],
                preds["validation_truncated"],
            ),
            "test_capped_truth": (data.test_last["RUL_capped"], preds["test"]),
            "test_raw_truth": (data.test_last["RUL"], preds["test"]),
        }

        for split, (truth, prediction) in evaluations.items():
            rows.append(
                {"model": name, "split": split}
                | score_predictions(truth, prediction)
            )

    return pd.DataFrame(rows)