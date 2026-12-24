import math

import pytest

from src.metrics import nasa_score, rmse


def test_rmse_of_perfect_prediction_is_zero():
    assert rmse([10, 20, 30], [10, 20, 30]) == 0.0


def test_rmse_known_value():
    # Errors are 3 and 4, so the RMSE is sqrt((9 + 16) / 2).
    assert rmse([0, 0], [3, 4]) == pytest.approx(math.sqrt(12.5))


def test_nasa_score_of_perfect_prediction_is_zero():
    assert nasa_score([10, 20], [10, 20]) == 0.0


def test_nasa_score_late_prediction():
    # Predicting 10 cycles too high: exp(10 / 10) - 1.
    assert nasa_score([50], [60]) == pytest.approx(math.e - 1)


def test_nasa_score_early_prediction():
    # Predicting 13 cycles too low: exp(13 / 13) - 1.
    assert nasa_score([50], [37]) == pytest.approx(math.e - 1)


def test_late_errors_are_penalized_more_than_early_errors():
    assert nasa_score([50], [60]) > nasa_score([50], [40])


def test_nasa_score_sums_over_engines():
    single = nasa_score([50], [60])

    assert nasa_score([50, 50], [60, 60]) == pytest.approx(2 * single)


def test_mismatched_lengths_raise_error():
    with pytest.raises(ValueError, match="but y_pred has"):
        rmse([1, 2, 3], [1, 2])


def test_empty_inputs_raise_error():
    with pytest.raises(ValueError, match="cannot be empty"):
        nasa_score([], [])


def test_non_finite_values_raise_error():
    with pytest.raises(ValueError, match="finite"):
        rmse([1.0, 2.0], [1.0, float("nan")])


def test_two_dimensional_input_raises_error():
    with pytest.raises(ValueError, match="one-dimensional"):
        rmse([[1, 2]], [[1, 2]])

def test_nasa_penalties_are_per_engine_and_sum_to_the_score():
    from src.metrics import nasa_penalties

    penalties = nasa_penalties([50, 50], [60, 37])

    assert penalties.shape == (2,)
    assert penalties[0] == pytest.approx(math.e - 1)
    assert penalties[1] == pytest.approx(math.e - 1)
    assert penalties.sum() == pytest.approx(nasa_score([50, 50], [60, 37]))