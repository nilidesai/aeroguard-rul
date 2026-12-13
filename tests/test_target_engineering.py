import pandas as pd
import pytest

from src.target_engineering import add_rul_targets


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "unit_number": [1, 1, 1, 2, 2, 2],
        "cycle": [1, 2, 3, 1, 2, 4],
    })


def test_calculates_rul_for_each_engine(sample_data):
    result = add_rul_targets(sample_data)

    assert result["RUL"].tolist() == [2, 1, 0, 3, 2, 0]


def test_applies_rul_cap(sample_data):
    result = add_rul_targets(sample_data, cap=2)

    assert result["RUL_capped"].tolist() == [2, 1, 0, 2, 2, 0]


def test_final_cycle_has_zero_rul(sample_data):
    result = add_rul_targets(sample_data)

    final_rows = result.loc[
        result.groupby("unit_number")["cycle"].idxmax()
    ]

    assert (final_rows["RUL"] == 0).all()
    assert (final_rows["RUL_capped"] == 0).all()


def test_does_not_modify_original_dataframe(sample_data):
    original = sample_data.copy()

    add_rul_targets(sample_data)

    pd.testing.assert_frame_equal(sample_data, original)


def test_rejects_missing_columns():
    df = pd.DataFrame({"cycle": [1, 2]})

    with pytest.raises(ValueError, match="Missing required columns"):
        add_rul_targets(df)


def test_rejects_empty_dataframe():
    df = pd.DataFrame(columns=["unit_number", "cycle"])

    with pytest.raises(ValueError, match="cannot be empty"):
        add_rul_targets(df)


@pytest.mark.parametrize("invalid_cap", [0, -1, 1.5, True])
def test_rejects_invalid_cap(sample_data, invalid_cap):
    with pytest.raises(ValueError, match="positive integer"):
        add_rul_targets(sample_data, cap=invalid_cap)
