import pandas as pd
import pytest

from src.cap_analysis import summarize_rul_cap_impact


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "unit_number": [1, 1, 2, 2, 3],
        "RUL": [200, 150, 125, 50, 0],
    })


def test_measures_cap_impact(sample_data):
    result = summarize_rul_cap_impact(sample_data, cap=125)

    assert result["record_count"] == 5
    assert result["capped_record_count"] == 2
    assert result["capped_record_percentage"] == 40
    assert result["affected_engine_count"] == 1
    assert result["uncapped_mean"] == 105
    assert result["capped_mean"] == 85
    assert result["total_rul_cycles_removed"] == 100


def test_no_observations_are_capped():
    df = pd.DataFrame({
        "unit_number": [1, 1],
        "RUL": [100, 50],
    })

    result = summarize_rul_cap_impact(df)

    assert result["capped_record_count"] == 0
    assert result["capped_record_percentage"] == 0
    assert result["total_rul_cycles_removed"] == 0


def test_rejects_missing_rul_column():
    df = pd.DataFrame({"unit_number": [1]})

    with pytest.raises(ValueError, match="Missing required columns"):
        summarize_rul_cap_impact(df)


def test_rejects_invalid_cap(sample_data):
    with pytest.raises(ValueError, match="positive integer"):
        summarize_rul_cap_impact(sample_data, cap=0)
