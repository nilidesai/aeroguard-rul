import numpy as np
import pandas as pd
import pytest

from src.baseline import (
    evaluate_baselines,
    make_baseline_models,
    prepare_data,
    score_predictions,
)
from src.sensor_screening import SENSOR_COLUMNS

CONDITIONS = [
    (0.0, 0.0, 100.0),
    (10.0, 0.25, 100.0),
    (20.0, 0.70, 100.0),
]


def make_engines(unit_ids, lengths, truncate=None, seed=0, multi=False):
    """Synthetic trajectories where sensor_2 rises as the engine ages."""
    rng = np.random.default_rng(seed)
    rows = []

    for unit, length in zip(unit_ids, lengths):
        last = truncate[unit] if truncate else length

        for cycle in range(1, last + 1):
            setting = CONDITIONS[cycle % 3] if multi else CONDITIONS[0]
            offset = 50.0 * (cycle % 3) if multi else 0.0
            row = {
                "unit_number": unit,
                "cycle": cycle,
                "setting_1": setting[0],
                "setting_2": setting[1],
                "setting_3": setting[2],
            }
            for sensor in SENSOR_COLUMNS:
                row[sensor] = 5.0

            row["sensor_2"] = cycle + offset + rng.normal(0, 0.5)
            row["sensor_3"] = rng.normal(0, 1.0)
            rows.append(row)

    return pd.DataFrame(rows)


def make_prepared(multi=False):
    unit_ids = list(range(1, 11))
    lengths = [60 + 5 * i for i in range(10)]
    train = make_engines(unit_ids, lengths, multi=multi)

    test_ids = [1, 2, 3]
    cut = {1: 30, 2: 40, 3: 50}
    test = make_engines(test_ids, [60, 70, 80], truncate=cut, seed=1,
                        multi=multi)
    rul = pd.DataFrame(
        {"unit_number": test_ids, "RUL": [60 - 30 + 5, 70 - 40, 80 - 50]}
    )

    return prepare_data(
        train, test, rul, cap=125, validation_fraction=0.3, seed=7,
        normalize_conditions=multi,
    )


def test_prepare_data_splits_engines_without_overlap():
    data = make_prepared()

    assert set(data.train["unit_number"]).isdisjoint(
        data.validation["unit_number"]
    )


def test_prepare_data_features_drop_constant_sensors():
    data = make_prepared()

    assert data.features == ["sensor_2", "sensor_3"]


def test_prepare_data_test_rows_are_last_cycles():
    data = make_prepared()

    assert data.test_last["cycle"].tolist() == [30, 40, 50]
    assert data.test_last["RUL"].tolist() == [35, 30, 30]


def test_prepare_data_with_conditions_normalizes_sensors():
    data = make_prepared(multi=True)

    assert "sensor_2" in data.features
    # Per-condition standardization removes the large condition offset.
    assert data.train["sensor_2"].abs().max() < 5


def test_baseline_table_has_every_model_and_split():
    result = evaluate_baselines(make_prepared())

    assert set(result["model"]) == set(make_baseline_models())
    assert set(result["split"]) == {
        "validation", "validation_truncated",
        "test_capped_truth", "test_raw_truth",
    }
    assert len(result) == 12


def test_trained_models_beat_the_mean_baseline_on_validation():
    result = evaluate_baselines(make_prepared())
    validation = result[result["split"] == "validation"].set_index("model")

    assert validation.loc["ridge", "rmse"] < validation.loc["mean", "rmse"]


def test_results_are_reproducible():
    first = evaluate_baselines(make_prepared(), seed=3)
    second = evaluate_baselines(make_prepared(), seed=3)

    pd.testing.assert_frame_equal(first, second)


def test_score_predictions_known_values():
    result = score_predictions([50, 50], [60, 37])

    assert result["n"] == 2
    assert result["nasa_score_sum"] == pytest.approx(2 * (np.e - 1))
    assert result["nasa_score_mean"] == pytest.approx(np.e - 1)
    assert result["rmse"] == pytest.approx(np.sqrt((100 + 169) / 2))

def test_collect_test_predictions_has_a_row_per_model_and_engine():
    from src.baseline import collect_test_predictions

    data = make_prepared()
    result = collect_test_predictions(data)

    assert len(result) == 3 * len(data.test_last)
    assert set(result.columns) == {
        "model", "unit_number", "true_rul", "true_rul_capped",
        "predicted_rul",
    }


def test_collected_predictions_are_clipped_to_the_valid_range():
    from src.baseline import collect_test_predictions

    result = collect_test_predictions(make_prepared(), cap=125)

    assert result["predicted_rul"].between(0, 125).all()


def test_collected_predictions_match_the_evaluation_table():
    from src.baseline import collect_test_predictions
    from src.metrics import rmse

    data = make_prepared()
    table = evaluate_baselines(data)
    collected = collect_test_predictions(data)

    for name, group in collected.groupby("model"):
        expected = table[
            (table["model"] == name) & (table["split"] == "test_capped_truth")
        ]["rmse"].iloc[0]

        assert rmse(
            group["true_rul_capped"], group["predicted_rul"]
        ) == pytest.approx(expected)

def make_prepared_with_history(multi=False, window=5):
    unit_ids = list(range(1, 11))
    lengths = [60 + 5 * i for i in range(10)]
    train = make_engines(unit_ids, lengths, multi=multi)

    test_ids = [1, 2, 3]
    cut = {1: 30, 2: 40, 3: 50}
    test = make_engines(test_ids, [60, 70, 80], truncate=cut, seed=1,
                        multi=multi)
    rul = pd.DataFrame(
        {"unit_number": test_ids, "RUL": [60 - 30 + 5, 70 - 40, 80 - 50]}
    )

    return prepare_data(
        train, test, rul, cap=125, validation_fraction=0.3, seed=7,
        normalize_conditions=multi, history_window=window,
    )


def test_history_window_adds_features_to_every_frame():
    plain = make_prepared()
    data = make_prepared_with_history()

    assert len(data.features) == 3 * len(plain.features)
    assert "sensor_2_mean5" in data.features
    assert "sensor_2_delta5" in data.features

    for frame in (data.train, data.validation, data.test_last):
        assert set(data.features) <= set(frame.columns)
        assert np.isfinite(frame[data.features].to_numpy()).all()


def test_history_window_test_rows_see_their_history():
    data = make_prepared_with_history(window=5)
    row = data.test_last[data.test_last["unit_number"] == 1].iloc[0]

    # engine 1 is cut at cycle 30, sensor_2 is about equal to the cycle
    assert row["cycle"] == 30
    assert row["sensor_2_mean5"] == pytest.approx(28.0, abs=1.5)
    assert row["sensor_2_delta5"] == pytest.approx(4.0, abs=2.0)


def test_history_window_keeps_one_row_per_test_engine():
    data = make_prepared_with_history()

    assert len(data.test_last) == 3
    assert data.test_last["unit_number"].is_unique


def test_history_window_works_with_condition_normalization():
    data = make_prepared_with_history(multi=True)

    assert "sensor_2_mean5" in data.features
    assert np.isfinite(data.train[data.features].to_numpy()).all()


def test_baselines_run_on_history_features():
    results = evaluate_baselines(make_prepared_with_history())

    assert len(results) == 12
    assert np.isfinite(results["rmse"]).all()

def test_truncated_validation_has_cuts_per_validation_engine():
    data = make_prepared()
    truncated = data.validation_truncated
    engines = data.validation["unit_number"].nunique()

    assert truncated["unit_number"].nunique() == engines
    assert len(truncated) == 5 * engines
    assert set(truncated["unit_number"]) == set(data.validation["unit_number"])


def test_truncated_validation_rows_are_scored_against_capped_rul():
    data = make_prepared()

    assert (data.validation_truncated["RUL"] >= 1).all()
    assert set(data.features) <= set(data.validation_truncated.columns)
    assert (
        data.validation_truncated["RUL_capped"]
        <= data.validation_truncated["RUL"]
    ).all()


def test_truncated_validation_keeps_history_features():
    data = make_prepared_with_history()

    assert "sensor_2_mean5" in data.validation_truncated.columns
    assert np.isfinite(data.validation_truncated[data.features].to_numpy()).all()

def prepare_with(**options):
    unit_ids = list(range(1, 11))
    lengths = [60 + 5 * i for i in range(10)]
    train = make_engines(unit_ids, lengths)
    test_ids = [1, 2, 3]
    test = make_engines(
        test_ids, [60, 70, 80], truncate={1: 30, 2: 40, 3: 50}, seed=1
    )
    rul = pd.DataFrame({"unit_number": test_ids, "RUL": [35, 30, 30]})

    return prepare_data(
        train, test, rul, cap=125, validation_fraction=0.3, seed=7, **options
    )


def test_age_mode_adds_the_cycle_count_as_a_feature():
    plain = prepare_with()
    with_age = prepare_with(feature_mode="sensors_age")

    assert with_age.features == plain.features + ["cycle"]
    assert "cycle" in with_age.test_last.columns


def test_age_only_mode_uses_the_cycle_count_and_nothing_else():
    data = prepare_with(feature_mode="age_only")

    assert data.features == ["cycle"]
    result = evaluate_baselines(data)
    assert np.isfinite(result["rmse"]).all()


def test_age_can_be_combined_with_history_features():
    data = prepare_with(feature_mode="sensors_age", history_window=5)

    assert "cycle" in data.features
    assert "sensor_2_mean5" in data.features


def test_feature_mode_validation():
    with pytest.raises(ValueError, match="feature_mode"):
        prepare_with(feature_mode="everything")

    with pytest.raises(ValueError, match="age_only"):
        prepare_with(feature_mode="age_only", history_window=5)