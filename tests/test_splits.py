import pandas as pd
import pytest

from src.splits import split_by_engine


def make_df(engine_count=10, rows_per_engine=5):
    rows = [
        {"unit_number": unit, "cycle": cycle}
        for unit in range(1, engine_count + 1)
        for cycle in range(1, rows_per_engine + 1)
    ]
    return pd.DataFrame(rows)


def test_no_engine_appears_on_both_sides():
    train, validation = split_by_engine(make_df())

    assert set(train["unit_number"]).isdisjoint(validation["unit_number"])


def test_all_rows_are_kept():
    df = make_df()

    train, validation = split_by_engine(df)

    assert len(train) + len(validation) == len(df)


def test_engines_are_kept_whole():
    train, validation = split_by_engine(make_df(rows_per_engine=5))

    assert (train.groupby("unit_number").size() == 5).all()
    assert (validation.groupby("unit_number").size() == 5).all()


def test_validation_fraction_sets_engine_count():
    _, validation = split_by_engine(
        make_df(engine_count=10), validation_fraction=0.3
    )

    assert validation["unit_number"].nunique() == 3


def test_same_seed_gives_same_split():
    first = split_by_engine(make_df(engine_count=20), seed=7)
    second = split_by_engine(make_df(engine_count=20), seed=7)

    pd.testing.assert_frame_equal(first[1], second[1])


def test_different_seeds_give_different_splits():
    df = make_df(engine_count=50)

    first = split_by_engine(df, seed=1)[1]["unit_number"].unique()
    second = split_by_engine(df, seed=2)[1]["unit_number"].unique()

    assert set(first) != set(second)


def test_both_sides_are_never_empty():
    train, validation = split_by_engine(
        make_df(engine_count=2), validation_fraction=0.01
    )

    assert not train.empty
    assert not validation.empty


def test_input_dataframe_is_not_modified():
    df = make_df()
    original = df.copy()

    split_by_engine(df)

    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("fraction", [0, 1, -0.1, 1.5])
def test_invalid_fraction_raises_error(fraction):
    with pytest.raises(ValueError, match="between 0 and 1"):
        split_by_engine(make_df(), validation_fraction=fraction)


def test_single_engine_raises_error():
    with pytest.raises(ValueError, match="At least two engines"):
        split_by_engine(make_df(engine_count=1))


def test_missing_column_raises_error():
    with pytest.raises(ValueError, match="unit_number"):
        split_by_engine(pd.DataFrame({"cycle": [1, 2]}))


def test_empty_dataframe_raises_error():
    with pytest.raises(ValueError, match="cannot be empty"):
        split_by_engine(make_df().iloc[0:0])