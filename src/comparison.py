import pandas as pd

from src.baseline import evaluate_baselines, prepare_data

# history_window = 0 means "no history features". Using 0 instead of None
# keeps the column numeric, so it sorts and groups without special cases.
NO_HISTORY = 0

SELECTION_SPLIT = "validation_truncated"
REPORT_SPLIT = "test_raw_truth"


def _check_windows(windows) -> list[int]:
    windows = list(windows)

    if not windows:
        raise ValueError("windows cannot be empty.")

    for window in windows:
        if isinstance(window, bool) or not isinstance(window, int):
            raise ValueError("Each window must be an integer.")

        if window != NO_HISTORY and window < 2:
            raise ValueError("A window must be 0 (no history) or at least 2.")

    if len(set(windows)) != len(windows):
        raise ValueError("windows contains duplicates.")

    return windows


def _check_seeds(seeds) -> list[int]:
    seeds = list(seeds)

    if not seeds:
        raise ValueError("seeds cannot be empty.")

    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("Each seed must be an integer.")

    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds contains duplicates.")

    return seeds


def run_window_comparison(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rul_df: pd.DataFrame,
    windows,
    seeds,
    cap: int = 125,
    normalize_conditions: bool = False,
) -> pd.DataFrame:
    """Score the baselines for every history window and every split seed.

    The seed changes which engines are held out for validation, where the
    validation cut points fall, and the boosting model's random state. The
    test set is the same in every run. Returns one row per seed, window,
    model and split.
    """
    windows = _check_windows(windows)
    seeds = _check_seeds(seeds)

    frames = []

    for seed in seeds:
        for window in windows:
            data = prepare_data(
                train_df,
                test_df,
                rul_df,
                cap=cap,
                seed=seed,
                normalize_conditions=normalize_conditions,
                history_window=None if window == NO_HISTORY else window,
            )
            result = evaluate_baselines(data, cap=cap, seed=seed)
            result.insert(0, "history_window", window)
            result.insert(0, "seed", seed)
            frames.append(result)

    return pd.concat(frames, ignore_index=True)


def summarize_comparison(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread of RMSE and NASA score across seeds.

    The spread is the sample standard deviation (NaN with a single seed).
    """
    required = {"seed", "history_window", "model", "split", "rmse",
                "nasa_score_sum"}
    missing = required - set(results.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if results.empty:
        raise ValueError("Results cannot be empty.")

    summary = (
        results.groupby(["model", "split", "history_window"], sort=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mean_rmse=("rmse", "mean"),
            std_rmse=("rmse", "std"),
            mean_nasa=("nasa_score_sum", "mean"),
            std_nasa=("nasa_score_sum", "std"),
        )
        .reset_index()
    )

    return summary


def select_window_per_seed(results: pd.DataFrame) -> pd.DataFrame:
    """Apply the selection rule separately for each seed and model.

    For each seed and trained model, pick the window with the lowest RMSE
    on truncated validation (ties go to the smaller window), then report
    the test result of that choice. The mean baseline is skipped because
    it ignores its inputs.
    """
    required = {"seed", "history_window", "model", "split", "rmse",
                "nasa_score_sum"}
    missing = required - set(results.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    trained = results[results["model"] != "mean"]
    validation = trained[trained["split"] == SELECTION_SPLIT]
    test = trained[trained["split"] == REPORT_SPLIT]

    if validation.empty or test.empty:
        raise ValueError(
            f"Results need both {SELECTION_SPLIT} and {REPORT_SPLIT} rows."
        )

    ordered = validation.sort_values(
        ["seed", "model", "rmse", "history_window"]
    )
    chosen = ordered.groupby(["seed", "model"], sort=True).head(1)

    merged = chosen.merge(
        test,
        on=["seed", "model", "history_window"],
        suffixes=("_validation", "_test"),
        validate="one_to_one",
    )

    return (
        merged[
            [
                "seed", "model", "history_window", "rmse_validation",
                "rmse_test", "nasa_score_sum_test",
            ]
        ]
        .rename(columns={"nasa_score_sum_test": "nasa_test"})
        .reset_index(drop=True)
    )


def run_feature_ablation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rul_df: pd.DataFrame,
    configs: dict,
    seeds,
    cap: int = 125,
    normalize_conditions: bool = False,
) -> pd.DataFrame:
    """Score the baselines for several named feature setups and split seeds.

    configs maps a name to prepare_data options, for example
    {"window 100": {"history_window": 100},
     "age only": {"feature_mode": "age_only"}}.
    Returns one row per seed, config, model and split.
    """
    if not configs:
        raise ValueError("configs cannot be empty.")

    seeds = _check_seeds(seeds)
    frames = []

    for seed in seeds:
        for name, options in configs.items():
            data = prepare_data(
                train_df,
                test_df,
                rul_df,
                cap=cap,
                seed=seed,
                normalize_conditions=normalize_conditions,
                **options,
            )
            result = evaluate_baselines(data, cap=cap, seed=seed)
            result.insert(0, "config", name)
            result.insert(0, "seed", seed)
            frames.append(result)

    return pd.concat(frames, ignore_index=True)


def summarize_ablation(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread of RMSE and NASA score across seeds, per config."""
    required = {"seed", "config", "model", "split", "rmse", "nasa_score_sum"}
    missing = required - set(results.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if results.empty:
        raise ValueError("Results cannot be empty.")

    return (
        results.groupby(["model", "split", "config"], sort=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mean_rmse=("rmse", "mean"),
            std_rmse=("rmse", "std"),
            mean_nasa=("nasa_score_sum", "mean"),
            std_nasa=("nasa_score_sum", "std"),
        )
        .reset_index()
    )