import numpy as np
import pandas as pd

from src.metrics import nasa_penalties, validate_pair


def summarize_errors(y_true, y_pred) -> dict:
    """Describe the direction and size of prediction errors.

    The error is d = predicted RUL - true RUL, so a positive d is a late
    prediction (the model thinks the engine has more life than it does)
    and a negative d is an early one. Means over an empty group are NaN.
    """
    true, pred = validate_pair(y_true, y_pred)
    d = pred - true

    late = d > 0
    early = d < 0

    penalties = nasa_penalties(true, pred)
    total_penalty = penalties.sum()
    late_penalty = penalties[d >= 0].sum()

    return {
        "n": len(d),
        "mean_error": float(d.mean()),
        "median_error": float(np.median(d)),
        "late_fraction": float(late.mean()),
        "early_fraction": float(early.mean()),
        "mean_late_error": float(d[late].mean()) if late.any() else float("nan"),
        "mean_early_error": float(d[early].mean()) if early.any() else float("nan"),
        "max_late_error": float(d.max()),
        "max_early_error": float(d.min()),
        "p90_abs_error": float(np.percentile(np.abs(d), 90)),
        "late_score_share": (
            float(late_penalty / total_penalty) if total_penalty > 0 else 0.0
        ),
    }


def summarize_errors_by_model(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize errors for each model against capped and raw truth.

    Expects the columns model, true_rul, true_rul_capped, predicted_rul,
    as produced by collect_test_predictions.
    """
    required = {"model", "true_rul", "true_rul_capped", "predicted_rul"}
    missing = required - set(predictions.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if predictions.empty:
        raise ValueError("Predictions cannot be empty.")

    rows = []

    for model, group in predictions.groupby("model", sort=False):
        for truth_name, truth_column in (
            ("capped", "true_rul_capped"),
            ("raw", "true_rul"),
        ):
            summary = summarize_errors(
                group[truth_column], group["predicted_rul"]
            )
            rows.append({"model": model, "truth": truth_name} | summary)

    return pd.DataFrame(rows)


def top_penalty_engines(predictions: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """List the engines that contribute most to each model's NASA score.

    Uses the raw true RUL, as the official score does. For each model the
    rows are the top_n engines by penalty, with each engine's share of
    the model's total score and the running (cumulative) share.
    """
    required = {"model", "unit_number", "true_rul", "predicted_rul"}
    missing = required - set(predictions.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if predictions.empty:
        raise ValueError("Predictions cannot be empty.")

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    rows = []

    for model, group in predictions.groupby("model", sort=False):
        penalties = nasa_penalties(group["true_rul"], group["predicted_rul"])
        total = penalties.sum()

        ranked = (
            group.assign(
                error=group["predicted_rul"] - group["true_rul"],
                penalty=penalties,
            )
            .sort_values("penalty", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
        share = ranked["penalty"] / total if total > 0 else 0.0

        ranked.insert(1, "rank", ranked.index + 1)
        ranked["share_of_score"] = share
        ranked["cumulative_share"] = share.cumsum() if total > 0 else 0.0

        rows.append(
            ranked[
                [
                    "model", "rank", "unit_number", "true_rul",
                    "predicted_rul", "error", "penalty",
                    "share_of_score", "cumulative_share",
                ]
            ]
        )

    return pd.concat(rows, ignore_index=True)