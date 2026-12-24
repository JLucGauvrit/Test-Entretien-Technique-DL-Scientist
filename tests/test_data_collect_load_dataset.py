"""Tests de `evaluations.data_collect.load_dataset` (chargement d'un jeu de données complet)."""

import pytest

from builders import acquisition_row, feature, rect_coords, write_dataset, write_geojson
from evaluations.data_collect import DETECTION_COLUMNS, Dataset, load_dataset


@pytest.fixture
def two_acquisitions():
    return [acquisition_row("a1", site_id="S1"), acquisition_row("a2", site_id="S2")]


def test_loads_every_source_and_acquisition(tmp_path, two_acquisitions):
    root = write_dataset(tmp_path, two_acquisitions, {
        "ground_truth": {"a1": [feature("vehicle-launcher")]},
        "baseline": {"a1": [feature("vehicle-launcher", score=0.7)]},
        "candidate": {"a1": [feature("vehicle-launcher", score=0.9),
                             feature("vehicle-armored", rect_coords(dx=0.001), score=0.2)]},
    })

    dataset = load_dataset(root)

    assert isinstance(dataset, Dataset)
    assert list(dataset.detections.columns) == list(DETECTION_COLUMNS)
    assert dataset.detections["source"].value_counts().to_dict() == {
        "candidate": 2, "ground_truth": 1, "baseline": 1}
    assert set(dataset.detections["acquisition_id"]) == {"a1"}
    assert dataset.warnings == []


def test_acquisition_without_objects_is_still_counted(tmp_path, two_acquisitions):
    # a2 n'a aucun objet ni aucune prédiction : elle doit rester dans les acquisitions
    root = write_dataset(tmp_path, two_acquisitions,
                         {"ground_truth": {"a1": [feature("vehicle-armored")]}})

    dataset = load_dataset(root)

    assert list(dataset.acquisitions["acquisition_id"]) == ["a1", "a2"]


def test_fully_empty_dataset_gives_empty_detection_table(tmp_path, two_acquisitions):
    dataset = load_dataset(write_dataset(tmp_path, two_acquisitions))

    assert len(dataset.detections) == 0
    assert list(dataset.detections.columns) == list(DETECTION_COLUMNS)


def test_ground_truth_score_is_missing(tmp_path, two_acquisitions):
    root = write_dataset(tmp_path, two_acquisitions,
                         {"ground_truth": {"a1": [feature("vehicle-armored")]}})

    gt = load_dataset(root).detections

    assert gt["score"].isna().all()


def test_missing_file_raises(tmp_path, two_acquisitions):
    root = write_dataset(tmp_path, two_acquisitions)
    (root / "candidate" / "a2.geojson").unlink()

    with pytest.raises(ValueError, match="candidate/.*manquant"):
        load_dataset(root)


def test_missing_source_folder_raises(tmp_path, two_acquisitions):
    root = write_dataset(tmp_path, two_acquisitions)
    for path in (root / "baseline").iterdir():
        path.unlink()
    (root / "baseline").rmdir()

    with pytest.raises(ValueError, match="baseline/"):
        load_dataset(root)


def test_extra_file_gives_warning_and_is_ignored(tmp_path, two_acquisitions):
    root = write_dataset(tmp_path, two_acquisitions)
    write_geojson(root / "baseline" / "a3.geojson", [feature("vehicle-armored", score=0.5)])

    dataset = load_dataset(root)

    assert any("baseline/" in w for w in dataset.warnings)
    assert "a3" not in set(dataset.detections["acquisition_id"])


@pytest.mark.parametrize("score", [None, -0.1, 1.5, "0.9", True, float("nan")])
def test_missing_or_out_of_range_prediction_score_raises(tmp_path, two_acquisitions, score):
    root = write_dataset(tmp_path, two_acquisitions,
                         {"baseline": {"a1": [feature("vehicle-armored", score=score)]}})

    with pytest.raises(ValueError, match="a1.geojson : Score"):
        load_dataset(root)


@pytest.mark.parametrize("score", [0.0, 1.0])
def test_scores_at_bounds_are_accepted(tmp_path, two_acquisitions, score):
    root = write_dataset(tmp_path, two_acquisitions,
                         {"candidate": {"a1": [feature("vehicle-armored", score=score)]}})

    assert len(load_dataset(root).detections) == 1


def test_invalid_polygon_gives_warning(tmp_path, two_acquisitions):
    bowtie = [[5.0, 45.0], [5.001, 45.001], [5.001, 45.0], [5.0, 45.001], [5.0, 45.0]]
    root = write_dataset(tmp_path, two_acquisitions,
                         {"ground_truth": {"a1": [feature("vehicle-armored", bowtie)]}})

    dataset = load_dataset(root)

    assert any("invalide" in w for w in dataset.warnings)


def test_without_argument_uses_data_dir_environment_variable(tmp_path, monkeypatch, two_acquisitions):
    write_dataset(tmp_path, two_acquisitions)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    assert len(load_dataset().acquisitions) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
