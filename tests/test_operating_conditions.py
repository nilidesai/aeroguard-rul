import numpy as np
import pandas as pd
import pytest

from src.operating_conditions import (
    ConditionScaler,
    assign_operating_condition,
)

CONDITION_0 = (0.001, 0.0005, 100.0)
CONDITION_5 = (42.004, 0.841, 100.0)


def make_df(rows):
    """rows: list of (settings tuple, sensor value)."""
    return pd.DataFrame(
        {
            "setting_1": [r[0][0] for r in rows],
            "setting_2": [r[0][1] for r in rows],
            "setting_3": [r[0][2] for r in rows],
            "sensor_a": [r[1] for r in rows],
            "sensor_b": [5.0 for _ in rows],
        }
    )


SENSORS = ["sensor_a", "sensor_b"]


def test_assigns_known_conditions_despite_noise():
    df = make_df([(CONDITION_0, 1.0), (CONDITION_5, 2.0)])

    assert assign_operating_condition(df).tolist() == [0, 5]


def test_unknown_settings_raise_error():
    df = make_df([((30.0, 0.5, 100.0), 1.0)])

    with pytest.raises(ValueError, match="no known condition"):
        assign_operating_condition(df)


def test_missing_setting_columns_raise_error():
    with pytest.raises(ValueError, match="Missing required columns"):
        assign_operating_condition(pd.DataFrame({"setting_1": [0.0]}))


def test_fit_transform_standardizes_each_condition():
    df = make_df(
        [
            (CONDITION_0, 1.0),
            (CONDITION_0, 3.0),
            (CONDITION_5, 100.0),
            (CONDITION_5, 300.0),
        ]
    )

    result = ConditionScaler(SENSORS).fit_transform(df)

    for rows in ([0, 1], [2, 3]):
        values = result.loc[rows, "sensor_a"]
        assert values.mean() == pytest.approx(0.0)
        assert values.std() == pytest.approx(1.0)


def test_constant_sensor_becomes_zero_not_nan():
    df = make_df([(CONDITION_0, 1.0), (CONDITION_0, 3.0)])

    result = ConditionScaler(SENSORS).fit_transform(df)

    assert (result["sensor_b"] == 0.0).all()


def test_transform_uses_training_statistics():
    train = make_df([(CONDITION_0, 10.0), (CONDITION_0, 30.0)])
    other = make_df([(CONDITION_0, 20.0)])

    scaler = ConditionScaler(SENSORS).fit(train)
    result = scaler.transform(other)

    # Training mean is 20, so a reading of 20 maps to exactly 0.
    assert result.loc[0, "sensor_a"] == pytest.approx(0.0)


def test_unseen_condition_raises_error():
    train = make_df([(CONDITION_0, 1.0), (CONDITION_0, 2.0)])
    other = make_df([(CONDITION_5, 1.0)])

    scaler = ConditionScaler(SENSORS).fit(train)

    with pytest.raises(ValueError, match="not present during fit"):
        scaler.transform(other)


def test_transform_before_fit_raises_error():
    with pytest.raises(ValueError, match="fitted first"):
        ConditionScaler(SENSORS).transform(
            make_df([(CONDITION_0, 1.0)])
        )


def test_input_dataframe_is_not_modified():
    df = make_df([(CONDITION_0, 1.0), (CONDITION_0, 3.0)])
    original = df.copy()

    ConditionScaler(SENSORS).fit_transform(df)

    pd.testing.assert_frame_equal(df, original)