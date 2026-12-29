import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.baseline import fit_predict_baselines, prepare_data
from src.conformal import (
    conformal_interval,
    conformal_lower_bound,
    group_conformal_interval,
    group_conformal_lower_bound,
    interval_metrics,
    lower_bound_metrics,
)
from src.data_loader import SUBSETS, load_subset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "extracted"
ASSETS_DIR = PROJECT_ROOT / "assets"

# FD002 and FD004 mix six operating conditions, so sensors are
# standardized within each condition (fit on training engines only).
MULTI_CONDITION_SUBSETS = {"FD002", "FD004"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Split conformal prediction intervals for the baselines."
    )
    parser.add_argument(
        "--subset", default="FD001", choices=sorted(SUBSETS)
    )
    parser.add_argument("--history-window", type=int, default=100)
    parser.add_argument(
        "--alphas", type=float, nargs="+", default=[0.2, 0.1, 0.05],
        help="Miscoverage levels; 0.1 targets 90% coverage.",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
        help="Each seed gives a different train / calibration split.",
    )
    parser.add_argument(
        "--near-failure", type=float, default=50,
        help="True RUL below this counts as near failure.",
    )
    parser.add_argument(
        "--truth", choices=["capped", "raw"], default="capped",
        help=(
            "Target used for calibration and for the main coverage figures. "
            "The models predict capped RUL, so capped is the default."
        ),
    )
    parser.add_argument(
        "--group-threshold", type=float, nargs="+", default=[50],
        help=(
            "Predicted-RUL cut points for the grouped method. 50 gives two "
            "groups: predicted below 50 cycles, and 50 or more."
        ),
    )
    parser.add_argument("--cap", type=int, default=125)
    return parser.parse_args()


def coverage_for(y_true, lower, upper, mask):
    """Coverage on a subset of test engines, NaN if the subset is empty."""
    if not mask.any():
        return float("nan"), 0

    result = interval_metrics(y_true[mask], lower[mask], upper[mask])
    return result["coverage"], result["n"]


def main():
    args = parse_args()

    train_df, test_df, rul_df = load_subset(DATA_DIR, args.subset)
    window = args.history_window if args.history_window > 0 else None

    rows = []

    for seed in args.seeds:
        data = prepare_data(
            train_df,
            test_df,
            rul_df,
            cap=args.cap,
            seed=seed,
            normalize_conditions=args.subset in MULTI_CONDITION_SUBSETS,
            history_window=window,
        )
        predictions = fit_predict_baselines(data, cap=args.cap, seed=seed)

        # Calibrate and score against the same target. The models predict
        # capped RUL, so capped is the default; raw is kept as a check.
        column = "RUL_capped" if args.truth == "capped" else "RUL"
        y_cal = data.validation_truncated[column].to_numpy()
        y_test = data.test_last[column].to_numpy()
        y_test_raw = data.test_last["RUL"].to_numpy()
        near = y_test < args.near_failure

        for model, preds in predictions.items():
            cal_pred = preds["validation_truncated"]
            test_pred = preds["test"]

            for alpha in args.alphas:
                methods = {
                    "overall": (
                        conformal_interval(y_cal, cal_pred, test_pred, alpha),
                        conformal_lower_bound(
                            y_cal, cal_pred, test_pred, alpha
                        ),
                    ),
                }

                # A group can have too few calibration points for a small
                # alpha. Skip the grouped method then, and say so.
                try:
                    methods["grouped"] = (
                        group_conformal_interval(
                            y_cal, cal_pred, test_pred,
                            args.group_threshold, alpha,
                        ),
                        group_conformal_lower_bound(
                            y_cal, cal_pred, test_pred,
                            args.group_threshold, alpha,
                        ),
                    )
                except ValueError as error:
                    print(
                        f"Skipped grouped method (seed {seed}, {model}, "
                        f"alpha {alpha}): {error}"
                    )

                for method, ((lower, upper), bound) in methods.items():
                    overall = interval_metrics(y_test, lower, upper)
                    cov_near, n_near = coverage_for(
                        y_test, lower, upper, near
                    )
                    cov_far, n_far = coverage_for(
                        y_test, lower, upper, ~near
                    )
                    width = upper - lower
                    coverage_raw = interval_metrics(
                        y_test_raw, lower, upper
                    )["coverage"]
                    bound_all = lower_bound_metrics(y_test, bound)
                    bound_near = (
                        float((y_test[near] >= bound[near]).mean())
                        if near.any() else float("nan")
                    )

                    rows.append(
                        {
                            "seed": seed,
                            "model": model,
                            "method": method,
                            "alpha": alpha,
                            "target": 1 - alpha,
                            "coverage": overall["coverage"],
                            "coverage_raw_truth": coverage_raw,
                            "mean_width": overall["mean_width"],
                            "median_width": overall["median_width"],
                            "mean_width_near_failure": (
                                float(width[near].mean())
                                if near.any() else float("nan")
                            ),
                            "coverage_near_failure": cov_near,
                            "n_near_failure": n_near,
                            "coverage_far": cov_far,
                            "n_far": n_far,
                            "lower_bound_coverage": bound_all["coverage"],
                            "lower_bound_mean_gap": bound_all["mean_gap"],
                            "lower_bound_coverage_near": bound_near,
                        }
                    )

    results = pd.DataFrame(rows)
    results.insert(0, "subset", args.subset)
    results.insert(1, "history_window", args.history_window)
    results.insert(2, "truth", args.truth)

    summary = (
        results.groupby(["model", "alpha", "method"], sort=False)
        .agg(
            target=("target", "first"),
            coverage=("coverage", "mean"),
            coverage_sd=("coverage", "std"),
            mean_width=("mean_width", "mean"),
            width_near=("mean_width_near_failure", "mean"),
            near_failure_coverage=("coverage_near_failure", "mean"),
            n_near=("n_near_failure", "first"),
            lower_bound_coverage=("lower_bound_coverage", "mean"),
            lower_bound_near=("lower_bound_coverage_near", "mean"),
            coverage_far=("coverage_far", "mean"),
        )
        .reset_index()
    )

    suffix = f"{args.subset}_window{args.history_window}_{args.truth}"
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(ASSETS_DIR / f"conformal_{suffix}.csv", index=False)
    summary.to_csv(ASSETS_DIR / f"conformal_summary_{suffix}.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    print(
        f"\n{args.subset}, history window {args.history_window}, seeds "
        f"{args.seeds}: calibrated on {args.truth} RUL, grouped at "
        f"predicted RUL {args.group_threshold}\n"
    )
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(
        f"\nNear failure means true RUL below {args.near_failure:g} cycles."
        f"\nSaved tables to: {ASSETS_DIR}"
    )


if __name__ == "__main__":
    main()