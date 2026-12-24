import math

import numpy as np
import pytest

from src.error_analysis import summarize_errors

TRUE = [50, 50, 50, 50]
PRED = [60, 40, 50, 70]  # errors: +10, -10, 0, +20


def test_error_direction_statistics():
    result = summarize_errors(TRUE, PRED)

    assert result["n"] == 4
    assert result["mean_error"] == pytest.approx(5.0)
    assert result["median_error"] == pytest.approx(5.0)
    assert result["late_fraction"] == pytest.approx(0.5)
    assert result["early_fraction"] == pytest.approx(0.25)


def test_error_size_statistics():
    result = summarize_errors(TRUE, PRED)

    assert result["mean_late_error"] == pytest.approx(15.0)
    assert result["mean_early_error"] == pytest.approx(-10.0)
    assert result["max_late_error"] == pytest.approx(20.0)
    assert result["max_early_error"] == pytest.approx(-10.0)
    assert result["p90_abs_error"] == pytest.approx(17.0)


def test_late_score_share_matches_hand_calculation():
    result = summarize_errors(TRUE, PRED)

    late = (math.exp(10 / 10) - 1) + 0 + (math.exp(20 / 10) - 1)
    early = math.exp(10 / 13) - 1

    assert result["late_score_share"] == pytest.approx(late / (late + early))


def test_all_late_predictions_have_full_late_share():
    result = summarize_errors([50, 50], [60, 70])

    assert result["late_score_share"] == pytest.approx(1.0)
    assert math.isnan(result["mean_early_error"])


def test_all_early_predictions_have_no_late_share():
    result = summarize_errors([50, 50], [40, 30])

    assert result["late_score_share"] == pytest.approx(0.0)
    assert math.isnan(result["mean_late_error"])


def test_perfect_predictions_do_not_divide_by_zero():
    result = summarize_errors([10, 20], [10, 20])

    assert result["late_score_share"] == 0.0
    assert result["mean_error"] == 0.0


def test_invalid_input_raises_error():
    with pytest.raises(ValueError, match="but y_pred has"):
        summarize_errors([1, 2, 3], [1, 2])

    with pytest.raises(ValueError, match="cannot be empty"):
        summarize_errors([], [])