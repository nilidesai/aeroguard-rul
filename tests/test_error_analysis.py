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

def make_predictions():
    import pandas as pd

    return pd.DataFrame(
        {
            "model": ["a", "a", "b", "b"],
            "true_rul": [150, 50, 150, 50],
            "true_rul_capped": [125, 50, 125, 50],
            "predicted_rul": [125, 60, 100, 40],
        }
    )


def test_summary_by_model_has_a_row_per_model_and_truth():
    from src.error_analysis import summarize_errors_by_model

    result = summarize_errors_by_model(make_predictions())

    assert len(result) == 4
    assert set(result["model"]) == {"a", "b"}
    assert set(result["truth"]) == {"capped", "raw"}


def test_summary_by_model_values():
    from src.error_analysis import summarize_errors_by_model

    result = summarize_errors_by_model(make_predictions())
    row = result[(result["model"] == "a") & (result["truth"] == "capped")]

    # Errors for model a against capped truth are 0 and +10.
    assert row["mean_error"].iloc[0] == pytest.approx(5.0)
    assert row["late_fraction"].iloc[0] == pytest.approx(0.5)


def test_summary_by_model_missing_columns_raise_error():
    import pandas as pd

    from src.error_analysis import summarize_errors_by_model

    with pytest.raises(ValueError, match="Missing required columns"):
        summarize_errors_by_model(pd.DataFrame({"model": ["a"]}))


def test_summary_by_model_empty_raises_error():
    from src.error_analysis import summarize_errors_by_model

    with pytest.raises(ValueError, match="cannot be empty"):
        summarize_errors_by_model(make_predictions().iloc[0:0])


def make_engine_predictions():
    import pandas as pd

    return pd.DataFrame(
        {
            "model": ["a"] * 3 + ["b"] * 3,
            "unit_number": [1, 2, 3, 1, 2, 3],
            "true_rul": [50, 50, 50, 50, 50, 50],
            "predicted_rul": [80, 50, 40, 55, 55, 55],
        }
    )


def test_top_penalty_engines_ranks_by_penalty():
    from src.error_analysis import top_penalty_engines

    result = top_penalty_engines(make_engine_predictions(), top_n=2)
    a = result[result["model"] == "a"]

    assert list(a["unit_number"]) == [1, 3]
    assert list(a["rank"]) == [1, 2]
    assert a["error"].iloc[0] == pytest.approx(30.0)
    assert a["penalty"].iloc[0] == pytest.approx(math.exp(3.0) - 1)


def test_top_penalty_engines_shares_sum_to_one_with_all_engines():
    from src.error_analysis import top_penalty_engines

    result = top_penalty_engines(make_engine_predictions(), top_n=3)

    for _, group in result.groupby("model"):
        assert group["share_of_score"].sum() == pytest.approx(1.0)
        assert group["cumulative_share"].iloc[-1] == pytest.approx(1.0)


def test_top_penalty_engines_handles_a_perfect_model():
    import pandas as pd

    from src.error_analysis import top_penalty_engines

    perfect = pd.DataFrame(
        {
            "model": ["a", "a"],
            "unit_number": [1, 2],
            "true_rul": [10, 20],
            "predicted_rul": [10, 20],
        }
    )
    result = top_penalty_engines(perfect, top_n=2)

    assert (result["share_of_score"] == 0).all()


def test_top_penalty_engines_validates_input():
    import pandas as pd

    from src.error_analysis import top_penalty_engines

    with pytest.raises(ValueError, match="Missing required columns"):
        top_penalty_engines(pd.DataFrame({"model": ["a"]}))

    with pytest.raises(ValueError, match="at least 1"):
        top_penalty_engines(make_engine_predictions(), top_n=0)

    with pytest.raises(ValueError, match="cannot be empty"):
        top_penalty_engines(make_engine_predictions().iloc[0:0])