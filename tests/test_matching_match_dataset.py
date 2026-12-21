"""Tests de `evaluations.matching.match_dataset` (appariement sur tout le jeu de données)."""

import math

import pandas as pd
import pytest
from shapely.geometry import Polygon

from builders import H, LAT0, W, acquisition_row, rect_coords
from evaluations.data_collect import DETECTION_COLUMNS, Dataset
from evaluations.matching import match_dataset
from evaluations.metrics import metrics_at_threshold

LAUNCHER, ARMORED = "vehicle-launcher", "vehicle-armored"


def rect(dx=0.0, dy=0.0, w=W, h=H):
    return Polygon(rect_coords(dx, dy, w, h))


def make_dataset(rows, acquisitions=("a1",)):
    """rows : (acquisition_id, source, class, score, geometry)."""
    acq = pd.DataFrame([acquisition_row(a, site_id=f"S{i}", provider=f"P{i}")
                        for i, a in enumerate(acquisitions)])
    return Dataset(acq, pd.DataFrame(rows, columns=list(DETECTION_COLUMNS)))


def test_perfect_prediction_is_a_true_positive():
    p, g = match_dataset(make_dataset([
        ("a1", "ground_truth", LAUNCHER, None, rect()),
        ("a1", "baseline", LAUNCHER, 0.7, rect()),
        ("a1", "candidate", LAUNCHER, 0.9, rect()),
    ]))

    assert p.set_index("source")["is_tp"].to_dict() == {"baseline": True, "candidate": True}
    assert g.set_index("source")["matched_score"].to_dict() == {"baseline": 0.7, "candidate": 0.9}


def test_ground_truth_table_has_one_row_per_object_and_per_model():
    _, g = match_dataset(make_dataset([
        ("a1", "ground_truth", LAUNCHER, None, rect()),
        ("a1", "ground_truth", ARMORED, None, rect(dx=0.001)),
    ]))

    assert len(g) == 4
    assert g.groupby("source").size().to_dict() == {"baseline": 2, "candidate": 2}
    assert g["matched_score"].isna().all()


def test_prediction_table_has_one_row_per_prediction():
    p, _ = match_dataset(make_dataset([
        ("a1", "ground_truth", LAUNCHER, None, rect()),
        ("a1", "baseline", LAUNCHER, 0.7, rect()),
        ("a1", "baseline", LAUNCHER, 0.3, rect(dx=0.001)),
        ("a1", "candidate", ARMORED, 0.9, rect(dx=0.002)),
    ]))

    assert p.groupby("source").size().to_dict() == {"baseline": 2, "candidate": 1}
    assert {"iou", "is_tp"} <= set(p.columns)


def test_wrong_class_is_not_matched():
    # Bonne position, mauvaise classe : un FP pour la prédiction, un FN pour l'objet
    p, g = match_dataset(make_dataset([
        ("a1", "ground_truth", LAUNCHER, None, rect()),
        ("a1", "baseline", ARMORED, 0.9, rect()),
    ]))

    assert not p["is_tp"].any()
    assert g["matched_score"].isna().all()


def test_prediction_in_another_acquisition_is_not_matched():
    p, g = match_dataset(make_dataset([
        ("a1", "ground_truth", LAUNCHER, None, rect()),
        ("a2", "baseline", LAUNCHER, 0.9, rect()),
    ], acquisitions=("a1", "a2")))

    assert not p["is_tp"].any()
    assert g["matched_score"].isna().all()


def test_models_are_matched_independently():
    # La baseline et le candidate peuvent tous deux trouver le même objet
    _, g = match_dataset(make_dataset([
        ("a1", "ground_truth", LAUNCHER, None, rect()),
        ("a1", "baseline", LAUNCHER, 0.6, rect()),
        ("a1", "candidate", LAUNCHER, 0.8, rect()),
    ]))

    assert g["matched_score"].notna().all()


def test_iou_threshold_is_applied():
    # Prédiction décalée de moitié en longitude : IoU = 1/3
    rows = [("a1", "ground_truth", LAUNCHER, None, rect()),
            ("a1", "baseline", LAUNCHER, 0.9, rect(dx=W / 2))]

    p_default, _ = match_dataset(make_dataset(rows))
    p_low, _ = match_dataset(make_dataset(rows), iou_threshold=0.3)

    assert p_default["iou"].iloc[0] == pytest.approx(1 / 3, rel=1e-6)
    assert not p_default["is_tp"].iloc[0]
    assert p_low["is_tp"].iloc[0]


def test_geometries_are_converted_to_meters():
    p, g = match_dataset(make_dataset([
        ("a1", "ground_truth", LAUNCHER, None, rect()),
        ("a1", "baseline", LAUNCHER, 0.9, rect()),
    ]))

    expected_area = (W * 111_320 * math.cos(math.radians(LAT0))) * (H * 110_540)
    assert p["geometry"].iloc[0].area == pytest.approx(expected_area, rel=1e-6)
    # le rectangle commence au centre de l'acquisition, qui devient l'origine (0, 0)
    assert g["geometry"].iloc[0].bounds[:2] == pytest.approx((0.0, 0.0), abs=1e-6)


def test_acquisition_metadata_is_kept_for_slicing():
    p, g = match_dataset(make_dataset([
        ("a1", "ground_truth", LAUNCHER, None, rect()),
        ("a2", "candidate", LAUNCHER, 0.9, rect()),
    ], acquisitions=("a1", "a2")))

    assert {"site_id", "provider", "snow_cover_pct"} <= set(p.columns) & set(g.columns)
    assert p["site_id"].iloc[0] == "S1"
    assert set(g["site_id"]) == {"S0"}


def test_groups_without_predictions_keep_boolean_is_tp_and_work_with_metrics():
    # Régression : a2 n'a aucune prédiction ; is_tp passait en object après concaténation
    # et metrics_at_threshold plantait (~is_tp donnait -1 / -2).
    p, g = match_dataset(make_dataset([
        ("a1", "ground_truth", LAUNCHER, None, rect()),
        ("a1", "baseline", LAUNCHER, 0.9, rect()),
        ("a1", "baseline", LAUNCHER, 0.8, rect(dx=0.001)),
        ("a2", "ground_truth", LAUNCHER, None, rect()),
    ], acquisitions=("a1", "a2")))

    assert p["is_tp"].dtype == bool

    out = metrics_at_threshold(p, g, 0.5).set_index(["source", "class"])
    assert (out.loc[("baseline", LAUNCHER), ["tp", "fp", "fn"]] == [1, 1, 1]).all()


def test_dataset_is_not_modified():
    dataset = make_dataset([("a1", "ground_truth", LAUNCHER, None, rect()),
                            ("a1", "baseline", LAUNCHER, 0.9, rect())])
    before = dataset.detections["geometry"].iloc[0]

    match_dataset(dataset)

    assert dataset.detections["geometry"].iloc[0].equals(before)
    assert list(dataset.detections.columns) == list(DETECTION_COLUMNS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
