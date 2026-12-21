"""Tests des méthodes de `evaluations.data_collect.Dataset` (summary, detections_with_metadata)."""

import pandas as pd
import pytest
from shapely.geometry import box

from evaluations.data_collect import CLASSES, SOURCES, DETECTION_COLUMNS, Dataset


@pytest.fixture
def dataset():
    acquisitions = pd.DataFrame({
        "acquisition_id": ["a1", "a2", "a3"],
        "site_id": ["S1", "S1", "S2"],
        "provider": ["MAXAR", "AIRBUS", "PLANET"],
    })
    detections = pd.DataFrame([
        ("a1", "ground_truth", "vehicle-launcher", None, box(0, 0, 1, 1)),
        ("a1", "ground_truth", "vehicle-launcher", None, box(2, 0, 3, 1)),
        ("a2", "ground_truth", "vehicle-armored", None, box(0, 0, 1, 1)),
        ("a1", "baseline", "vehicle-launcher", 0.6, box(0, 0, 1, 1)),
        ("a3", "candidate", "vehicle-military", 0.3, box(0, 0, 1, 1)),
    ], columns=list(DETECTION_COLUMNS))
    return Dataset(acquisitions, detections, warnings=["attention"])


def test_summary_counts_acquisitions_and_sites(dataset):
    summary = dataset.summary()

    assert summary["n_acquisitions"] == 3
    assert summary["n_sites"] == 2
    assert summary["warnings"] == ["attention"]


def test_summary_counts_objects_per_source_and_class(dataset):
    counts = dataset.summary()["n_objects"]

    assert counts["ground_truth"]["vehicle-launcher"] == 2
    assert counts["ground_truth"]["vehicle-armored"] == 1
    assert counts["baseline"]["vehicle-launcher"] == 1
    assert counts["candidate"]["vehicle-military"] == 1


def test_summary_reports_zero_for_absent_source_and_class(dataset):
    counts = dataset.summary()["n_objects"]

    assert set(counts) == set(SOURCES)
    assert all(set(per_class) == set(CLASSES) for per_class in counts.values())
    assert counts["baseline"]["vehicle-armored"] == 0
    assert counts["candidate"]["vehicle-launcher"] == 0


def test_summary_values_are_plain_ints(dataset):
    # summary() est renvoyé tel quel par l'API : il doit être sérialisable en JSON
    counts = dataset.summary()["n_objects"]

    assert all(type(n) is int for per_class in counts.values() for n in per_class.values())
    assert type(dataset.summary()["n_sites"]) is int


def test_detections_with_metadata_adds_acquisition_columns(dataset):
    df = dataset.detections_with_metadata()

    assert len(df) == len(dataset.detections)
    assert {"site_id", "provider"} <= set(df.columns)
    assert df.loc[df["source"] == "candidate", "site_id"].iloc[0] == "S2"
    assert df.loc[df["source"] == "baseline", "provider"].iloc[0] == "MAXAR"


def test_detections_with_metadata_does_not_modify_detections(dataset):
    before = list(dataset.detections.columns)

    dataset.detections_with_metadata()

    assert list(dataset.detections.columns) == before


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
