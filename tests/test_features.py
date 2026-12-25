import pandas as pd
import pytest

from src.features import (
    attach_test_rul,
    last_cycle_rows,
    select_feature_columns,
)

SENSORS = ["sensor_a", "sensor_b", "sensor_c"]


def make_sensor_df():
    return pd.DataFrame(
        {
            "sensor_a": [1.0, 2.0, 3.0],
            "sensor_b": [5.0, 5.0, 5.0],
            "sensor_c": [0.0, 1e-12, 0.0],
        }
    )


# select_feature_columns

def test_constant_sensors_are_dropped():
    assert select_feature_columns(make_sensor_df(), SENSORS) == ["sensor_a"]


def test_tolerance_controls_what_counts_as_constant():
    result = select_feature_columns(
        make_sensor_df(), SENSORS, constant_tolerance=0.0
    )

    assert result == ["sensor_a", "sensor_c"]


def test_feature_order_follows_input_order():
    df = pd.DataFrame({"z": [1.0, 2.0], "a": [3.0, 5.0]})

    assert select_feature_columns(df, ["z", "a"]) == ["z", "a"]


def test_missing_sensor_columns_raise_error():
    with pytest.raises(ValueError, match="Missing required columns"):
        select_feature_columns(make_sensor_df(), SENSORS + ["sensor_d"])


def test_empty_dataframe_raises_error_for_features():
    with pytest.raises(ValueError, match="cannot be empty"):
        select_feature_columns(make_sensor_df().iloc[0:0], SENSORS)


def test_negative_tolerance_raises_error():
    with pytest.raises(ValueError, match="cannot be negative"):
        select_feature_columns(
            make_sensor_df(), SENSORS, constant_tolerance=-1
        )


def test_all_constant_sensors_raise_error():
    df = pd.DataFrame({"sensor_a": [1.0, 1.0], "sensor_b": [2.0, 2.0]})

    with pytest.raises(ValueError, match="No varying sensors"):
        select_feature_columns(df, ["sensor_a", "sensor_b"])


# last_cycle_rows

def make_trajectories():
    # Deliberately unordered, with a non-default index.
    return pd.DataFrame(
        {
            "unit_number": [2, 1, 1, 2, 1],
            "cycle": [1, 2, 3, 2, 1],
            "value": [20, 12, 13, 22, 11],
        },
        index=[10, 10, 11, 12, 13],
    )


def test_last_cycle_rows_keeps_one_row_per_engine():
    result = last_cycle_rows(make_trajectories())

    assert result["unit_number"].tolist() == [1, 2]


def test_last_cycle_rows_picks_the_highest_cycle():
    result = last_cycle_rows(make_trajectories())

    assert result["cycle"].tolist() == [3, 2]
    assert result["value"].tolist() == [13, 22]


def test_last_cycle_rows_missing_columns_raise_error():
    with pytest.raises(ValueError, match="Missing required columns"):
        last_cycle_rows(pd.DataFrame({"unit_number": [1]}))


def test_last_cycle_rows_empty_raises_error():
    with pytest.raises(ValueError, match="cannot be empty"):
        last_cycle_rows(make_trajectories().iloc[0:0])


# attach_test_rul

def make_test_last():
    return pd.DataFrame({"unit_number": [1, 2], "cycle": [30, 40]})


def make_rul():
    return pd.DataFrame({"unit_number": [2, 1], "RUL": [200, 50]})


def test_attach_test_rul_matches_by_engine():
    result = attach_test_rul(make_test_last(), make_rul())

    assert result["RUL"].tolist() == [50, 200]


def test_attach_test_rul_caps_true_values():
    result = attach_test_rul(make_test_last(), make_rul(), cap=125)

    assert result["RUL_capped"].tolist() == [50, 125]


def test_attach_test_rul_mismatched_engines_raise_error():
    rul = pd.DataFrame({"unit_number": [1, 3], "RUL": [50, 60]})

    with pytest.raises(ValueError, match="do not match"):
        attach_test_rul(make_test_last(), rul)


def test_attach_test_rul_duplicate_engines_raise_error():
    test_last = pd.DataFrame({"unit_number": [1, 1], "cycle": [30, 31]})

    with pytest.raises(ValueError, match="one row per engine"):
        attach_test_rul(test_last, make_rul())


def test_attach_test_rul_existing_rul_column_raises_error():
    test_last = make_test_last().assign(RUL=[1, 2])

    with pytest.raises(ValueError, match="already contains"):
        attach_test_rul(test_last, make_rul())


@pytest.mark.parametrize("cap", [0, -5, True, 12.5])
def test_attach_test_rul_invalid_cap_raises_error(cap):
    with pytest.raises(ValueError, match="positive integer"):
        attach_test_rul(make_test_last(), make_rul(), cap=cap)


def test_attach_test_rul_missing_columns_raise_error():
    with pytest.raises(ValueError, match="unit_number and RUL"):
        attach_test_rul(make_test_last(), pd.DataFrame({"x": [1]}))

def make_history_df():
    return pd.DataFrame(
        {
            "unit_number": [1] * 5 + [2] * 3,
            "cycle": [1, 2, 3, 4, 5, 1, 2, 3],
            "sensor_2": [1.0, 2.0, 4.0, 7.0, 11.0, 100.0, 100.0, 100.0],
        }
    )


def test_history_features_known_values():
    from src.features import add_history_features

    result = add_history_features(make_history_df(), ["sensor_2"], window=3)
    first = result[result["unit_number"] == 1]

    assert first["sensor_2_mean3"].tolist() == pytest.approx(
        [1.0, 1.5, 7 / 3, 13 / 3, 22 / 3]
    )
    # value now minus value two cycles earlier; engine start uses its first value
    assert first["sensor_2_delta3"].tolist() == pytest.approx(
        [0.0, 1.0, 3.0, 5.0, 7.0]
    )


def test_history_features_do_not_mix_engines():
    from src.features import add_history_features

    result = add_history_features(make_history_df(), ["sensor_2"], window=3)
    second = result[result["unit_number"] == 2]

    assert second["sensor_2_mean3"].tolist() == pytest.approx([100.0] * 3)
    assert second["sensor_2_delta3"].tolist() == pytest.approx([0.0] * 3)


def test_history_features_never_look_at_future_rows():
    from src.features import add_history_features

    original = make_history_df()
    changed = original.copy()
    changed.loc[4, "sensor_2"] = 9999.0  # engine 1, last cycle

    before = add_history_features(original, ["sensor_2"], window=3)
    after = add_history_features(changed, ["sensor_2"], window=3)

    columns = ["sensor_2_mean3", "sensor_2_delta3"]
    pd.testing.assert_frame_equal(
        before.loc[:3, columns], after.loc[:3, columns]
    )


def test_history_features_sort_rows_and_keep_input_unchanged():
    from src.features import add_history_features

    shuffled = make_history_df().sample(frac=1, random_state=0)
    snapshot = shuffled.copy()

    result = add_history_features(shuffled, ["sensor_2"], window=3)

    pd.testing.assert_frame_equal(shuffled, snapshot)
    assert result["unit_number"].tolist() == [1] * 5 + [2] * 3
    assert result["cycle"].tolist() == [1, 2, 3, 4, 5, 1, 2, 3]
    assert result["sensor_2_mean3"].iloc[4] == pytest.approx(22 / 3)


def test_history_features_validate_input():
    from src.features import add_history_features

    df = make_history_df()

    with pytest.raises(ValueError, match="Missing required columns"):
        add_history_features(df, ["sensor_3"])

    with pytest.raises(ValueError, match="cannot be empty"):
        add_history_features(df.iloc[0:0], ["sensor_2"])

    for bad_window in (1, 0, 2.5, True):
        with pytest.raises(ValueError, match="window"):
            add_history_features(df, ["sensor_2"], window=bad_window)

    duplicated = pd.concat([df, df.iloc[[0]]])
    with pytest.raises(ValueError, match="Duplicate"):
        add_history_features(duplicated, ["sensor_2"])