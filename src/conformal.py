import math

import numpy as np


def _as_vector(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if array.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values.")

    return array


def _check_alpha(alpha: float) -> None:
    if isinstance(alpha, bool) or not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")


def _check_pair(y_cal, pred_cal) -> tuple[np.ndarray, np.ndarray]:
    y = _as_vector(y_cal, "y_cal")
    pred = _as_vector(pred_cal, "pred_cal")

    if len(y) != len(pred):
        raise ValueError("y_cal and pred_cal must have the same length.")

    return y, pred


def conformal_quantile(scores, alpha: float) -> float:
    """The conformal threshold for calibration scores at level 1 - alpha.

    With n calibration scores this is the k-th smallest, where
    k = ceil((n + 1) * (1 - alpha)). Using n + 1 instead of n is what makes
    coverage hold for a new point drawn from the same distribution as the
    calibration points: coverage is at least 1 - alpha on average over
    calibration sets.
    """
    _check_alpha(alpha)
    ordered = np.sort(_as_vector(scores, "scores"))
    n = len(ordered)

    # round() guards against float noise such as 10 * 0.9 = 9.000000000000002
    k = math.ceil(round((n + 1) * (1 - alpha), 9))

    if k > n:
        raise ValueError(
            f"{n} calibration points are too few for alpha={alpha}; "
            f"at least {k} are needed."
        )

    return float(ordered[k - 1])


def conformal_interval(
    y_cal, pred_cal, pred_test, alpha: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided interval pred +- q, with q from absolute calibration errors.

    Both ends are clipped at 0 because RUL cannot be negative. Clipping
    only removes values the truth can never take, so coverage is unchanged.
    """
    y, pred = _check_pair(y_cal, pred_cal)
    test = _as_vector(pred_test, "pred_test")

    q = conformal_quantile(np.abs(y - pred), alpha)

    return np.clip(test - q, 0, None), np.clip(test + q, 0, None)


def conformal_lower_bound(
    y_cal, pred_cal, pred_test, alpha: float = 0.1
) -> np.ndarray:
    """One-sided lower bound: the true RUL is above it with 1 - alpha coverage.

    Late errors (predicted minus true, positive) are the costly ones, so
    the threshold comes from those signed errors alone. A maintenance team
    can plan against this bound.
    """
    y, pred = _check_pair(y_cal, pred_cal)
    test = _as_vector(pred_test, "pred_test")

    q = conformal_quantile(pred - y, alpha)

    return np.clip(test - q, 0, None)


def interval_metrics(y_true, lower, upper) -> dict:
    """Coverage and width of two-sided intervals."""
    y = _as_vector(y_true, "y_true")
    low = _as_vector(lower, "lower")
    high = _as_vector(upper, "upper")

    if not len(y) == len(low) == len(high):
        raise ValueError("y_true, lower and upper must have the same length.")

    if (low > high).any():
        raise ValueError("lower cannot exceed upper.")

    width = high - low

    return {
        "n": len(y),
        "coverage": float(((y >= low) & (y <= high)).mean()),
        "mean_width": float(width.mean()),
        "median_width": float(np.median(width)),
    }


def lower_bound_metrics(y_true, lower) -> dict:
    """Coverage of one-sided lower bounds, and how far below truth they sit."""
    y = _as_vector(y_true, "y_true")
    low = _as_vector(lower, "lower")

    if len(y) != len(low):
        raise ValueError("y_true and lower must have the same length.")

    return {
        "n": len(y),
        "coverage": float((y >= low).mean()),
        "mean_gap": float((y - low).mean()),
    }


def _group_ids(pred, thresholds) -> np.ndarray:
    """Group index of each prediction: 0 below the first threshold, and so on."""
    cuts = _as_vector(thresholds, "thresholds")

    if (np.diff(cuts) <= 0).any():
        raise ValueError("thresholds must be strictly increasing.")

    return np.digitize(pred, cuts)


def _group_quantiles(scores, groups_cal, groups_test, alpha) -> np.ndarray:
    """For each test point, the threshold from its own calibration group."""
    q_by_group = {}

    for group in np.unique(groups_test):
        group_scores = scores[groups_cal == group]

        if group_scores.size == 0:
            raise ValueError(
                f"No calibration points fall in group {group}; "
                f"use fewer or different thresholds."
            )

        try:
            q_by_group[group] = conformal_quantile(group_scores, alpha)
        except ValueError as error:
            raise ValueError(f"Group {group}: {error}") from error

    return np.array([q_by_group[group] for group in groups_test])


def group_conformal_interval(
    y_cal, pred_cal, pred_test, thresholds, alpha: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided intervals with a separate threshold for each prediction group.

    Groups come from the predicted RUL only (for example below 50 cycles
    and 50 or more), so no true label is needed to place a test engine in
    its group. Coverage then holds within each group, not only on average,
    provided calibration and test points in a group are drawn alike. Each
    group needs enough calibration points for the chosen alpha.
    """
    y, pred = _check_pair(y_cal, pred_cal)
    test = _as_vector(pred_test, "pred_test")

    q = _group_quantiles(
        np.abs(y - pred),
        _group_ids(pred, thresholds),
        _group_ids(test, thresholds),
        alpha,
    )

    return np.clip(test - q, 0, None), np.clip(test + q, 0, None)


def group_conformal_lower_bound(
    y_cal, pred_cal, pred_test, thresholds, alpha: float = 0.1
) -> np.ndarray:
    """One-sided lower bounds with a separate threshold for each group."""
    y, pred = _check_pair(y_cal, pred_cal)
    test = _as_vector(pred_test, "pred_test")

    q = _group_quantiles(
        pred - y,
        _group_ids(pred, thresholds),
        _group_ids(test, thresholds),
        alpha,
    )

    return np.clip(test - q, 0, None)