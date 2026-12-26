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

def make_trajectories(lengths=(40, 50, 60)):
    rows = []
    for unit, length in enumerate(lengths, start=1):
        for cycle in range(1, length + 1):
            rows.append(
                {"unit_number": unit, "cycle": cycle, "sensor_2": cycle * 1.5}
            )
    return pd.DataFrame(rows)


def test_truncation_points_give_the_requested_cuts_per_engine():
    from src.splits import sample_truncation_points

    result = sample_truncation_points(make_trajectories(), n_cuts=4)

    assert result.groupby("unit_number").size().tolist() == [4, 4, 4]


def test_truncation_points_stay_inside_the_allowed_range():
    from src.splits import sample_truncation_points

    df = make_trajectories()
    result = sample_truncation_points(df, n_cuts=8, min_cycle=30)
    last = df.groupby("unit_number")["cycle"].max()

    assert (result["cycle"] >= 30).all()
    assert (result["cycle"] < result["unit_number"].map(last)).all()


def test_truncation_points_have_no_repeats_and_are_reproducible():
    from src.splits import sample_truncation_points

    df = make_trajectories()
    first = sample_truncation_points(df, n_cuts=8, seed=3)
    second = sample_truncation_points(df, n_cuts=8, seed=3)
    other = sample_truncation_points(df, n_cuts=8, seed=4)

    assert not first.duplicated(["unit_number", "cycle"]).any()
    pd.testing.assert_frame_equal(first, second)
    assert not first["cycle"].equals(other["cycle"])


def test_truncation_points_use_every_candidate_when_there_are_few():
    from src.splits import sample_truncation_points

    result = sample_truncation_points(
        make_trajectories((33,)), n_cuts=10, min_cycle=30
    )

    # candidates are cycles 30, 31, 32 (the last cycle, 33, is excluded)
    assert result["cycle"].tolist() == [30, 31, 32]


def test_truncation_points_short_engine_raises_error():
    from src.splits import sample_truncation_points

    with pytest.raises(ValueError, match="Engine 1"):
        sample_truncation_points(make_trajectories((30,)), min_cycle=30)


def test_truncation_points_validate_input():
    from src.splits import sample_truncation_points

    df = make_trajectories()

    with pytest.raises(ValueError, match="Missing required columns"):
        sample_truncation_points(df[["unit_number"]])

    with pytest.raises(ValueError, match="cannot be empty"):
        sample_truncation_points(df.iloc[0:0])

    for name in ("n_cuts", "min_cycle"):
        for bad in (0, 2.5, True):
            with pytest.raises(ValueError, match=name):
                sample_truncation_points(df, **{name: bad})


def test_history_features_on_a_cut_engine_match_the_full_engine():
    from src.features import add_history_features
    from src.splits import sample_truncation_points

    df = make_trajectories()
    full = add_history_features(df, ["sensor_2"], window=5)
    cuts = sample_truncation_points(full, n_cuts=3, seed=1)

    for _, cut in cuts.iterrows():
        truncated = df[
            (df["unit_number"] == cut["unit_number"])
            & (df["cycle"] <= cut["cycle"])
        ]
        recomputed = add_history_features(truncated, ["sensor_2"], window=5)
        last = recomputed.iloc[-1]

        assert last["sensor_2_mean5"] == pytest.approx(cut["sensor_2_mean5"])
        assert last["sensor_2_delta5"] == pytest.approx(cut["sensor_2_delta5"])