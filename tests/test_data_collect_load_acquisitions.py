"""Tests de `evaluations.data_collect.load_acquisitions` (lecture de acquisitions.csv)."""

import pandas as pd
import pytest

from builders import acquisition_row
from evaluations.data_collect import (
    ACQUISITION_COLUMNS, FILLED_COLUMNS, NUMERIC_COLUMNS, load_acquisitions,
)


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_reads_one_row_per_acquisition(tmp_path):
    path = write_csv(tmp_path / "acquisitions.csv",
                     [acquisition_row("a1"), acquisition_row("a2", site_id="S2")])

    df = load_acquisitions(path)

    assert list(df["acquisition_id"]) == ["a1", "a2"]
    assert set(ACQUISITION_COLUMNS) <= set(df.columns)


def test_ids_are_read_as_strings_and_keep_leading_zeros(tmp_path):
    path = write_csv(tmp_path / "acquisitions.csv",
                     [acquisition_row("001", site_id="007")])

    df = load_acquisitions(path)

    assert df["acquisition_id"].iloc[0] == "001"
    assert df["site_id"].iloc[0] == "007"


def test_date_is_parsed_as_datetime(tmp_path):
    path = write_csv(tmp_path / "acquisitions.csv", [acquisition_row("a1", date="2024-06-30")])

    df = load_acquisitions(path)

    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df["date"].iloc[0] == pd.Timestamp("2024-06-30")


def test_missing_column_raises(tmp_path):
    row = acquisition_row("a1")
    del row["gsd_m"]
    path = write_csv(tmp_path / "acquisitions.csv", [row])

    with pytest.raises(ValueError, match="gsd_m"):
        load_acquisitions(path)


def test_duplicated_acquisition_id_raises(tmp_path):
    path = write_csv(tmp_path / "acquisitions.csv", [acquisition_row("a1"), acquisition_row("a1")])

    with pytest.raises(ValueError, match="double"):
        load_acquisitions(path)


def test_badly_formatted_date_raises(tmp_path):
    path = write_csv(tmp_path / "acquisitions.csv", [acquisition_row("a1", date="15/01/2025")])

    with pytest.raises(ValueError, match="acquisitions.csv : date .*ligne 2"):
        load_acquisitions(path)


@pytest.mark.parametrize("column", FILLED_COLUMNS)
def test_empty_value_raises_and_names_column_and_line(tmp_path, column):
    path = write_csv(tmp_path / "acquisitions.csv",
                     [acquisition_row("a1"), {**acquisition_row("a2"), column: None}])

    with pytest.raises(ValueError, match=f"acquisitions.csv : {column} .*ligne 3"):
        load_acquisitions(path)


@pytest.mark.parametrize("column", NUMERIC_COLUMNS)
def test_text_in_a_numeric_column_raises(tmp_path, column):
    path = write_csv(tmp_path / "acquisitions.csv", [acquisition_row("a1", **{column: "abc"})])

    with pytest.raises(ValueError, match=f"acquisitions.csv : {column} .*nombres"):
        load_acquisitions(path)


def test_empty_acquisition_condition_is_accepted(tmp_path):
    # La neige ne sert qu'aux sous-groupes : son absence n'empêche pas l'évaluation
    path = write_csv(tmp_path / "acquisitions.csv", [acquisition_row("a1", snow_cover_pct=None)])

    assert len(load_acquisitions(path)) == 1


def test_extra_columns_are_kept(tmp_path):
    path = write_csv(tmp_path / "acquisitions.csv", [acquisition_row("a1", comment="ok")])

    assert "comment" in load_acquisitions(path).columns


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
