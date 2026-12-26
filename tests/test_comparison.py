import numpy as np
import pandas as pd
import pytest

from src.comparison import (
    run_window_comparison,
    select_window_per_seed,
    summarize_comparison,
)
from src.sensor_screening import SENSOR_COLUMNS


def make_engines(unit_ids, lengths, truncate=None, seed=0):
    """Synthetic trajectories where sensor_2 rises as the engine ages."""
    rng = np.random.default_rng(seed)
    rows = []

    for unit, length in zip(unit_ids, lengths):
        last = truncate[unit] if truncate else length

        for cycle in range(1, last + 1):
            row = {
                "unit_number": unit,
                "cycle": cycle,
                "setting_1": 0.0,
                "setting_2": 0.0,
                "setting_3": 100.0,
            }
            for sensor in SENSOR_COLUMNS:
                row[sensor] = 5.0

            row["sensor_2"] = cycle + rng.normal(0, 0.5)
            row["sensor_3"] = rng.normal(0, 1.0)
            rows.append(row)

    return pd.DataFrame(rows)


def make_inputs():
    train = make_engines(range(1, 11), [60 + 5 * i for i in range(10)])
    test = make_engines(
        [1, 2, 3], [60, 70, 80], truncate={1: 40, 2: 50, 3: 60}, seed=1
    )
    rul = pd.DataFrame({"unit_number": [1, 2, 3], "RUL": [20, 20, 20]})
    return train, test, rul


def run(windows=(0, 5), seeds=(0, 1)):
    train, test, rul = make_inputs()
    return run_window_comparison(
        train, test, rul, windows=windows, seeds=seeds
    )


def test_comparison_has_a_row_for_every_combination():
    result = run(windows=(0, 5), seeds=(0, 1))

    # 2 seeds x 2 windows x 3 models x 4 splits
    assert len(result) == 48
    assert set(result["history_window"]) == {0, 5}
    assert set(result["seed"]) == {0, 1}


def test_comparison_is_reproducible():
    pd.testing.assert_frame_equal(run(), run())


def test_different_seeds_change_the_validation_results():
    result = run(windows=(0,), seeds=(0, 1))
    rows = result[
        (result["model"] == "ridge") & (result["split"] == "validation")
    ].set_index("seed")

    assert rows.loc[0, "rmse"] != rows.loc[1, "rmse"]


def test_comparison_validates_windows_and_seeds():
    train, test, rul = make_inputs()

    for bad_windows in ([], [1], [5, 5], [2.5], [True]):
        with pytest.raises(ValueError):
            run_window_comparison(
                train, test, rul, windows=bad_windows, seeds=[0]
            )

    for bad_seeds in ([], [0, 0], [1.5]):
        with pytest.raises(ValueError):
            run_window_comparison(
                train, test, rul, windows=[0], seeds=bad_seeds
            )


def make_results():
    rows = []
    # seed, window, model, split, rmse, nasa
    data = [
        (0, 0, "ridge", "validation_truncated", 20.0, 10),
        (0, 5, "ridge", "validation_truncated", 18.0, 11),
        (0, 15, "ridge", "validation_truncated", 18.0, 12),
        (0, 0, "ridge", "test_raw_truth", 21.0, 100),
        (0, 5, "ridge", "test_raw_truth", 19.0, 90),
        (0, 15, "ridge", "test_raw_truth", 25.0, 300),
        (1, 0, "ridge", "validation_truncated", 17.0, 10),
        (1, 5, "ridge", "validation_truncated", 18.0, 11),
        (1, 15, "ridge", "validation_truncated", 19.0, 12),
        (1, 0, "ridge", "test_raw_truth", 22.0, 110),
        (1, 5, "ridge", "test_raw_truth", 20.0, 95),
        (1, 15, "ridge", "test_raw_truth", 24.0, 250),
        (0, 5, "mean", "validation_truncated", 1.0, 1),
        (0, 5, "mean", "test_raw_truth", 1.0, 1),
    ]
    for seed, window, model, split, rmse, nasa in data:
        rows.append(
            {"seed": seed, "history_window": window, "model": model,
             "split": split, "rmse": rmse, "nasa_score_sum": nasa}
        )
    return pd.DataFrame(rows)


def test_summary_reports_mean_and_spread_across_seeds():
    summary = summarize_comparison(make_results())
    row = summary[
        (summary["model"] == "ridge")
        & (summary["split"] == "test_raw_truth")
        & (summary["history_window"] == 0)
    ].iloc[0]

    assert row["n_seeds"] == 2
    assert row["mean_rmse"] == pytest.approx(21.5)
    assert row["std_rmse"] == pytest.approx(np.std([21.0, 22.0], ddof=1))
    assert row["mean_nasa"] == pytest.approx(105.0)


def test_selection_uses_validation_and_reports_the_test_result():
    chosen = select_window_per_seed(make_results())
    by_seed = chosen.set_index("seed")

    # seed 0: windows 5 and 15 tie on validation, the smaller one wins
    assert by_seed.loc[0, "history_window"] == 5
    assert by_seed.loc[0, "rmse_test"] == pytest.approx(19.0)
    # seed 1: no history has the lowest validation RMSE
    assert by_seed.loc[1, "history_window"] == 0
    assert by_seed.loc[1, "rmse_test"] == pytest.approx(22.0)
    assert by_seed.loc[1, "nasa_test"] == 110


def test_selection_skips_the_mean_baseline():
    chosen = select_window_per_seed(make_results())

    assert set(chosen["model"]) == {"ridge"}


def test_summary_and_selection_validate_input():
    with pytest.raises(ValueError, match="Missing required columns"):
        summarize_comparison(pd.DataFrame({"seed": [0]}))

    with pytest.raises(ValueError, match="cannot be empty"):
        summarize_comparison(make_results().iloc[0:0])

    with pytest.raises(ValueError, match="Missing required columns"):
        select_window_per_seed(pd.DataFrame({"seed": [0]}))

    only_validation = make_results()
    only_validation = only_validation[
        only_validation["split"] == "validation_truncated"
    ]
    with pytest.raises(ValueError, match="need both"):
        select_window_per_seed(only_validation)