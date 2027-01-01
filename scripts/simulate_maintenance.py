import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.baseline import fit_predict_baselines, prepare_data
from src.conformal import conformal_lower_bound, group_conformal_lower_bound
from src.data_loader import SUBSETS, load_subset
from src.maintenance import constant_schedule, expected_cost, simulate_policy


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "extracted"
ASSETS_DIR = PROJECT_ROOT / "assets"

# FD002 and FD004 mix six operating conditions, so sensors are
# standardized within each condition (fit on training engines only).
MULTI_CONDITION_SUBSETS = {"FD002", "FD004"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare maintenance scheduling policies on the test engines."
        )
    )
    parser.add_argument(
        "--subset", default="FD001", choices=sorted(SUBSETS)
    )
    parser.add_argument("--history-window", type=int, default=100)
    parser.add_argument(
        "--alphas", type=float, nargs="+", default=[0.2, 0.1, 0.05],
        help="Accepted failure rate for the calibrated policies.",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
    )
    parser.add_argument(
        "--group-threshold", type=float, nargs="+", default=[50],
    )
    parser.add_argument(
        "--failure-costs", type=float, nargs="+", default=[50, 100, 200],
        help="Assumed cost of one failure, in cycles of wasted life.",
    )
    parser.add_argument("--cap", type=int, default=125)
    return parser.parse_args()


def main():
    args = parse_args()

    train_df, test_df, rul_df = load_subset(DATA_DIR, args.subset)
    window = args.history_window if args.history_window > 0 else None

    rows = []

    def record(seed, model, policy, alpha, schedule, y_test):
        metrics = simulate_policy(y_test, schedule)
        row = {
            "seed": seed,
            "model": model,
            "policy": policy,
            "alpha": alpha,
            "failure_rate": metrics["failure_rate"],
            "mean_wasted": metrics["mean_wasted"],
        }
        for cost in args.failure_costs:
            row[f"cost_{cost:g}"] = expected_cost(metrics, cost)
        rows.append(row)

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

        # Everything is scored against capped RUL: maintenance is planned
        # within the 125-cycle range the models can predict.
        y_cal = data.validation_truncated["RUL_capped"].to_numpy()
        y_test = data.test_last["RUL_capped"].to_numpy()
        n_test = len(y_test)

        for alpha in args.alphas:
            t = constant_schedule(y_cal, alpha)
            record(
                seed, "none", "constant time", alpha,
                np.full(n_test, t), y_test,
            )

        for model, preds in predictions.items():
            if model == "mean":
                continue

            cal_pred = preds["validation_truncated"]
            test_pred = preds["test"]

            record(
                seed, model, "prediction as is", float("nan"),
                test_pred, y_test,
            )

            for alpha in args.alphas:
                record(
                    seed, model, "lower bound", alpha,
                    conformal_lower_bound(y_cal, cal_pred, test_pred, alpha),
                    y_test,
                )
                try:
                    grouped = group_conformal_lower_bound(
                        y_cal, cal_pred, test_pred,
                        args.group_threshold, alpha,
                    )
                except ValueError as error:
                    print(
                        f"Skipped grouped policy (seed {seed}, {model}, "
                        f"alpha {alpha}): {error}"
                    )
                    continue

                record(
                    seed, model, "grouped lower bound", alpha,
                    grouped, y_test,
                )

    results = pd.DataFrame(rows)
    results.insert(0, "subset", args.subset)
    results.insert(1, "history_window", args.history_window)

    cost_columns = [f"cost_{cost:g}" for cost in args.failure_costs]
    summary = (
        results.groupby(["model", "policy", "alpha"], sort=False, dropna=False)
        .agg(
            n_seeds=("seed", "nunique"),
            failure_rate=("failure_rate", "mean"),
            failure_sd=("failure_rate", "std"),
            mean_wasted=("mean_wasted", "mean"),
            **{column: (column, "mean") for column in cost_columns},
        )
        .reset_index()
    )

    suffix = f"{args.subset}_window{args.history_window}"
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(ASSETS_DIR / f"maintenance_{suffix}.csv", index=False)
    summary.to_csv(
        ASSETS_DIR / f"maintenance_summary_{suffix}.csv", index=False
    )

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    print(
        f"\n{args.subset}, history window {args.history_window}, seeds "
        f"{args.seeds}: planned maintenance on the {n_test} test engines\n"
    )
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(
        "\nfailure_rate: share of engines that fail before the planned "
        "time. mean_wasted: unused cycles per engine at maintenance. "
        "cost_N: failure_rate * N + mean_wasted."
        f"\nSaved tables to: {ASSETS_DIR}"
    )


if __name__ == "__main__":
    main()