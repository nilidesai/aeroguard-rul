import numpy as np


def _validate_pair(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)

    if true.ndim != 1 or pred.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional.")

    if true.shape != pred.shape:
        raise ValueError(
            f"y_true has {true.shape[0]} values, "
            f"but y_pred has {pred.shape[0]}."
        )

    if true.size == 0:
        raise ValueError("Inputs cannot be empty.")

    if not (np.isfinite(true).all() and np.isfinite(pred).all()):
        raise ValueError("Inputs must contain only finite values.")

    return true, pred


def rmse(y_true, y_pred) -> float:
    """Root mean squared error, in cycles."""
    true, pred = _validate_pair(y_true, y_pred)

    return float(np.sqrt(np.mean((pred - true) ** 2)))


def nasa_score(y_true, y_pred) -> float:
    """NASA asymmetric scoring function for RUL prediction (lower is better).

    With d = predicted RUL - true RUL, each engine contributes
    exp(-d / 13) - 1 when d < 0 (early prediction) and
    exp(d / 10) - 1 when d >= 0 (late prediction). Late predictions are
    penalized more heavily because they risk running an engine past failure.

    The score is a sum over engines, so it grows with the number of
    engines and should only be compared on the same test set.
    """
    true, pred = _validate_pair(y_true, y_pred)
    d = pred - true

    penalties = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)

    return float(penalties.sum())