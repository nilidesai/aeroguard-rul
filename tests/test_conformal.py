import numpy as np
import pytest

from src.conformal import (
    conformal_interval,
    conformal_lower_bound,
    conformal_quantile,
    interval_metrics,
    lower_bound_metrics,
)


def test_quantile_picks_the_expected_order_statistic():
    scores = list(range(1, 11))  # n = 10

    # k = ceil(11 * 0.9) = 10, ceil(11 * 0.8) = 9
    assert conformal_quantile(scores, 0.1) == 10
    assert conformal_quantile(scores, 0.2) == 9


def test_quantile_ignores_input_order():
    assert conformal_quantile([5, 1, 4, 2, 3, 9, 8, 7, 6, 10], 0.2) == 9


def test_quantile_is_not_thrown_off_by_float_error():
    # (9 + 1) * 0.9 is 9.000000000000002 in floating point, but k should be 9
    assert conformal_quantile(list(range(1, 10)), 0.1) == 9


def test_quantile_with_too_few_points_raises_error():
    with pytest.raises(ValueError, match="too few"):
        conformal_quantile([1, 2, 3], 0.1)


@pytest.mark.parametrize("alpha", [0, 1, -0.1, 1.5, True])
def test_invalid_alpha_raises_error(alpha):
    with pytest.raises(ValueError, match="alpha"):
        conformal_quantile([1, 2, 3], alpha)


def test_bad_inputs_raise_errors():
    with pytest.raises(ValueError, match="empty"):
        conformal_quantile([], 0.1)

    with pytest.raises(ValueError, match="finite"):
        conformal_quantile([1, np.nan, 3], 0.5)

    with pytest.raises(ValueError, match="same length"):
        conformal_interval([1, 2, 3], [1, 2], [1], alpha=0.5)

    with pytest.raises(ValueError, match="one-dimensional"):
        conformal_quantile([[1, 2], [3, 4]], 0.5)


def make_calibration():
    # absolute errors 1..10, signed errors (pred - true) are -5..+5 style
    y = np.full(10, 50.0)
    pred = y + np.array([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5], dtype=float)
    return y, pred


def test_interval_is_symmetric_around_the_prediction():
    y, pred = make_calibration()
    lower, upper = conformal_interval(y, pred, [60.0, 80.0], alpha=0.2)

    # absolute errors are 1,1,2,2,3,3,4,4,5,5; k = 9 gives q = 5
    assert upper.tolist() == [65.0, 85.0]
    assert lower.tolist() == [55.0, 75.0]


def test_interval_lower_end_is_clipped_at_zero():
    y, pred = make_calibration()
    lower, upper = conformal_interval(y, pred, [3.0], alpha=0.2)

    assert lower[0] == 0.0
    assert upper[0] == 8.0


def test_lower_bound_uses_late_errors_only():
    y, pred = make_calibration()
    lower = conformal_lower_bound(y, pred, [60.0], alpha=0.2)

    # signed errors are -5..-1, 1..5; k = 9 gives q = 4
    assert lower[0] == pytest.approx(56.0)


def test_lower_bound_is_never_negative():
    y, pred = make_calibration()

    assert conformal_lower_bound(y, pred, [1.0], alpha=0.2)[0] == 0.0


def simulate(n, rng):
    truth = rng.uniform(10, 120, size=n)
    # skewed errors, larger for long-lived engines
    noise = rng.gamma(2.0, 6.0, size=n) * rng.choice([-1, 1], size=n)
    return truth, truth + noise * (0.5 + truth / 100)


def test_interval_coverage_matches_the_target_in_a_simulation():
    rng = np.random.default_rng(0)
    y_cal, p_cal = simulate(1000, rng)
    y_test, p_test = simulate(20000, rng)

    lower, upper = conformal_interval(y_cal, p_cal, p_test, alpha=0.1)
    metrics = interval_metrics(y_test, lower, upper)

    assert metrics["coverage"] == pytest.approx(0.90, abs=0.02)


def test_lower_bound_coverage_matches_the_target_in_a_simulation():
    rng = np.random.default_rng(1)
    y_cal, p_cal = simulate(1000, rng)
    y_test, p_test = simulate(20000, rng)

    lower = conformal_lower_bound(y_cal, p_cal, p_test, alpha=0.1)
    metrics = lower_bound_metrics(y_test, lower)

    assert metrics["coverage"] == pytest.approx(0.90, abs=0.02)


def test_interval_metrics_known_values():
    result = interval_metrics([5, 10, 20], [0, 8, 21], [6, 12, 25])

    assert result["n"] == 3
    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["mean_width"] == pytest.approx((6 + 4 + 4) / 3)
    assert result["median_width"] == pytest.approx(4.0)


def test_lower_bound_metrics_known_values():
    result = lower_bound_metrics([10, 20, 30], [5, 25, 30])

    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["mean_gap"] == pytest.approx((5 - 5 + 0) / 3)


def test_metrics_validate_input():
    with pytest.raises(ValueError, match="same length"):
        interval_metrics([1, 2], [0], [3])

    with pytest.raises(ValueError, match="cannot exceed"):
        interval_metrics([1], [5], [3])

    with pytest.raises(ValueError, match="same length"):
        lower_bound_metrics([1, 2], [0])


def test_interval_stays_valid_when_a_prediction_is_below_zero():
    y, pred = make_calibration()
    lower, upper = conformal_interval(y, pred, [-20.0], alpha=0.2)

    assert lower[0] == 0.0
    assert upper[0] == 0.0