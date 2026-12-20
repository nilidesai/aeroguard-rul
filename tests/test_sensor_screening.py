import numpy as np
import pandas as pd
import pytest

from src.sensor_screening import screen_sensors


def make_df():
    rows = []
    for unit in (1, 2):
        n = 10
        for cycle in range(1, n + 1):
            rows.append(
                {
                    "unit_number": unit,
                    "cycle": cycle,
                    "RUL_capped": n - cycle,
                    "up": float(cycle),
                    "down": float(-cycle),
                    "flat": 5.0,
                }
            )
    return pd.DataFrame(rows)


SENSORS = ["up", "down", "flat"]


def test_detects_constant_sensor():
    result = screen_sensors(make_df(), SENSORS).set_index("sensor")

    assert bool(result.loc["flat", "is_constant"]) is True
    assert bool(result.loc["up", "is_constant"]) is False


def test_trend_sign_and_size():
    result = screen_sensors(make_df(), SENSORS).set_index("sensor")

    assert result.loc["up", "engine_trend"] == pytest.approx(1.0)
    assert result.loc["down", "engine_trend"] == pytest.approx(-1.0)
    assert result.loc["down", "abs_engine_trend"] == pytest.approx(1.0)


def test_rul_correlation_sign():
    result = screen_sensors(make_df(), SENSORS).set_index("sensor")

    # RUL falls as cycle rises, so an increasing sensor correlates negatively.
    assert result.loc["up", "rul_spearman"] == pytest.approx(-1.0)
    assert result.loc["down", "rul_spearman"] == pytest.approx(1.0)


def test_constant_sensor_has_no_trend():
    result = screen_sensors(make_df(), SENSORS).set_index("sensor")

    assert np.isnan(result.loc["flat", "engine_trend"])


def test_missing_columns_raise_error():
    with pytest.raises(ValueError, match="Missing required columns"):
        screen_sensors(make_df().drop(columns=["RUL_capped"]), SENSORS)


def test_empty_dataframe_raises_error():
    with pytest.raises(ValueError, match="cannot be empty"):
        screen_sensors(make_df().iloc[0:0], SENSORS)