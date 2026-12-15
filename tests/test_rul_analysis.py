import pandas as pd
import pytest

from src.rul_analysis import summarize_rul_distribution


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "unit_number": [1, 1, 2, 2],
        "RUL": [3, 2, 1, 0],
    })


def test_calculates_distribution_statistics(sample_data):
    result = summarize_rul_distribution(sample_data, "FD001")

    assert result["subset"] == "FD001"
    assert result["engine_count"] == 2
    assert result["record_count"] == 4
    assert result["min_rul"] == 0
    assert result["max_rul"] == 3
    assert result["mean_rul"] == 1.5
    assert result["median_rul"] == 1.5
    assert result["p25"] == 0.75
    assert result["p75"] == 2.25


def test_rejects_missing_rul_column():
    df = pd.DataFrame({"unit_number": [1, 1]})

    with pytest.raises(ValueError, match="RUL column"):
        summarize_rul_distribution(df, "FD001")


def test_rejects_empty_dataframe():
    df = pd.DataFrame(columns=["unit_number", "RUL"])

    with pytest.raises(ValueError, match="cannot be empty"):
        summarize_rul_distribution(df, "FD001")


def test_rejects_missing_rul_values():
    df = pd.DataFrame({
        "unit_number": [1, 1],
        "RUL": [2, None],
    })

    with pytest.raises(ValueError, match="missing values"):
        summarize_rul_distribution(df, "FD001")
