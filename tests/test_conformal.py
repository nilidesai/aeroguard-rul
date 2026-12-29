import numpy as np
import pytest

from src.conformal import (
    conformal_interval,
    group_conformal_interval,
    group_conformal_lower_bound,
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

def make_two_group_calibration():
    # group 0 (prediction below 50): absolute errors 1..10
    # group 1 (prediction 50 or more): absolute errors 10, 20, ..., 100
    pred = np.array([20.0] * 10 + [80.0] * 10)
    errors = np.array(list(range(1, 11)) + list(range(10, 101, 10)), float)
    return pred - errors, pred  # truth is below prediction: late errors


def test_group_interval_uses_each_groups_own_threshold():
    y, pred = make_two_group_calibration()
    lower, upper = group_conformal_interval(
        y, pred, [30.0, 90.0], thresholds=[50], alpha=0.2
    )

    # k = ceil(11 * 0.8) = 9: group 0 gives 9, group 1 gives 90
    assert upper.tolist() == [39.0, 180.0]
    assert lower.tolist() == [21.0, 0.0]


def test_group_threshold_differs_from_the_overall_one():
    y, pred = make_two_group_calibration()
    _, overall_upper = conformal_interval(y, pred, [30.0], alpha=0.2)
    _, group_upper = group_conformal_interval(
        y, pred, [30.0], thresholds=[50], alpha=0.2
    )

    assert group_upper[0] < overall_upper[0]


def test_group_lower_bound_uses_late_errors_of_its_own_group():
    y, pred = make_two_group_calibration()
    lower = group_conformal_lower_bound(
        y, pred, [30.0, 90.0], thresholds=[50], alpha=0.2
    )

    assert lower.tolist() == [21.0, 0.0]


def test_group_with_no_calibration_points_raises_error():
    y, pred = make_two_group_calibration()

    # the test prediction of 120 falls in a group with no calibration points
    with pytest.raises(ValueError, match="No calibration points"):
        group_conformal_interval(y, pred, [120.0], thresholds=[50, 100])


def test_group_with_too_few_calibration_points_raises_error():
    y, pred = make_two_group_calibration()

    with pytest.raises(ValueError, match="Group 0"):
        group_conformal_interval(
            y, pred, [30.0], thresholds=[50], alpha=0.05
        )


def test_thresholds_must_increase():
    y, pred = make_two_group_calibration()

    with pytest.raises(ValueError, match="strictly increasing"):
        group_conformal_interval(y, pred, [30.0], thresholds=[50, 40])


def simulate_heteroscedastic(n, rng):
    truth = rng.uniform(5, 125, size=n)
    # the error grows with the remaining life, as it often does for RUL
    pred = truth + rng.normal(0, 1, size=n) * (2 + 0.25 * truth)
    return truth, np.clip(pred, 0, None)


def test_group_intervals_cover_each_group_when_one_overall_threshold_does_not():
    rng = np.random.default_rng(2)
    y_cal, p_cal = simulate_heteroscedastic(20000, rng)
    y_test, p_test = simulate_heteroscedastic(40000, rng)
    low_group = p_test < 50
    high_group = ~low_group

    lo, hi = conformal_interval(y_cal, p_cal, p_test, alpha=0.1)
    glo, ghi = group_conformal_interval(
        y_cal, p_cal, p_test, thresholds=[50], alpha=0.1
    )

    def coverage(low, high, mask):
        return interval_metrics(y_test[mask], low[mask], high[mask])["coverage"]

    # one threshold over-covers the low group and under-covers the high one
    assert coverage(lo, hi, low_group) > 0.93
    assert coverage(lo, hi, high_group) < 0.88
    # a threshold per group covers both close to the target
    assert coverage(glo, ghi, low_group) == pytest.approx(0.90, abs=0.015)
    assert coverage(glo, ghi, high_group) == pytest.approx(0.90, abs=0.015)

    # and the low-prediction intervals are clearly narrower
    assert (ghi - glo)[low_group].mean() < 0.8 * (hi - lo)[low_group].mean()