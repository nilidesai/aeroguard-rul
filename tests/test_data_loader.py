import pytest

from src.data_loader import load_test_rul, load_train_data


def make_row(engine_id, cycle):
    """Create one valid synthetic C-MAPSS record."""
    return [
        engine_id,
        cycle,
        0.1,
        0.2,
        0.3,
        *[100.0] * 21,
    ]


def write_dataset(path, rows):
    """Write synthetic records in the original whitespace format."""
    content = "\n".join(
        " ".join(map(str, row)) for row in rows
    )
    path.write_text(content)


# Trajectory validation tests

def test_out_of_order_engine_ids_raise_error(tmp_path):
    path = tmp_path / "train_FD001.txt"
    write_dataset(path, [make_row(2, 1), make_row(1, 1)])

    with pytest.raises(ValueError, match="out-of-order engine IDs"):
        load_train_data(tmp_path, "FD001")


def test_invalid_engine_id_raises_error(tmp_path):
    path = tmp_path / "train_FD001.txt"
    write_dataset(path, [make_row(0, 1)])

    with pytest.raises(ValueError, match="invalid engine IDs"):
        load_train_data(tmp_path, "FD001")


def test_non_finite_sensor_value_raises_error(tmp_path):
    path = tmp_path / "train_FD001.txt"
    row = make_row(1, 1)
    row[-1] = float("nan")
    write_dataset(path, [row])

    with pytest.raises(ValueError, match="Non-finite values"):
        load_train_data(tmp_path, "FD001")


# RUL validation tests

def test_load_test_rul_maps_labels_to_sorted_engine_ids(tmp_path):
    path = tmp_path / "RUL_FD001.txt"
    path.write_text("10\n20\n")

    result = load_test_rul(tmp_path, "FD001", [2, 1])

    assert result["unit_number"].tolist() == [1, 2]
    assert result["RUL"].tolist() == [10, 20]
    assert result["RUL"].dtype.kind == "i"


def test_negative_rul_raises_error(tmp_path):
    path = tmp_path / "RUL_FD001.txt"
    path.write_text("10\n-2\n")

    with pytest.raises(ValueError, match="Negative RUL"):
        load_test_rul(tmp_path, "FD001", [1, 2])


def test_rul_label_count_must_match_engine_count(tmp_path):
    path = tmp_path / "RUL_FD001.txt"
    path.write_text("10\n20\n")

    with pytest.raises(ValueError, match="contains 2 labels"):
        load_test_rul(tmp_path, "FD001", [1])


def test_multiple_rul_columns_raise_error(tmp_path):
    path = tmp_path / "RUL_FD001.txt"
    path.write_text("10 99\n20 88\n")

    with pytest.raises(ValueError, match="Expected 1 RUL column"):
        load_test_rul(tmp_path, "FD001", [1, 2])


def test_duplicate_test_engine_ids_raise_error(tmp_path):
    path = tmp_path / "RUL_FD001.txt"
    path.write_text("10\n20\n")

    with pytest.raises(ValueError, match="must be unique"):
        load_test_rul(tmp_path, "FD001", [1, 1])


def test_empty_test_engine_ids_raise_error(tmp_path):
    path = tmp_path / "RUL_FD001.txt"
    path.write_text("10\n")

    with pytest.raises(ValueError, match="At least one"):
        load_test_rul(tmp_path, "FD001", [])


def test_empty_training_file_raises_error(tmp_path):
    path = tmp_path / "train_FD001.txt"
    path.write_text("")

    with pytest.raises(ValueError, match="is empty"):
        load_train_data(tmp_path, "FD001")


def test_fractional_rul_values_raise_error(tmp_path):
    path = tmp_path / "RUL_FD001.txt"
    path.write_text("10.5\n20\n")

    with pytest.raises(ValueError, match="RUL values must be integers"):
        load_test_rul(tmp_path, "FD001", [1, 2])


# General loader tests

def test_load_valid_training_data(tmp_path):
    path = tmp_path / "train_FD001.txt"
    write_dataset(
        path,
        [make_row(1, 1), make_row(1, 2), make_row(2, 1)],
    )

    df = load_train_data(tmp_path, "FD001")

    assert df.shape == (3, 26)
    assert df["unit_number"].nunique() == 2
    assert df["cycle"].tolist() == [1, 2, 1]


def test_missing_training_file_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_train_data(tmp_path, "FD001")


def test_invalid_subset_raises_error(tmp_path):
    with pytest.raises(ValueError, match="Unsupported subset"):
        load_train_data(tmp_path, "FD005")


def test_wrong_column_count_raises_error(tmp_path):
    path = tmp_path / "train_FD001.txt"
    path.write_text("1 1 0.1 0.2 0.3\n")

    with pytest.raises(ValueError, match="Expected 26 columns"):
        load_train_data(tmp_path, "FD001")


def test_duplicate_engine_cycle_raises_error(tmp_path):
    path = tmp_path / "train_FD001.txt"
    write_dataset(path, [make_row(1, 1), make_row(1, 1)])

    with pytest.raises(ValueError, match="duplicate"):
        load_train_data(tmp_path, "FD001")


def test_non_increasing_cycles_raise_error(tmp_path):
    path = tmp_path / "train_FD001.txt"
    write_dataset(
        path,
        [make_row(1, 1), make_row(1, 3), make_row(1, 2)],
    )

    with pytest.raises(ValueError, match="non-increasing"):
        load_train_data(tmp_path, "FD001")