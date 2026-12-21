"""Tests de `evaluations.data_collect.load_geojson` (lecture d'un fichier GeoJSON)."""

import json

import pytest

from builders import feature, rect_coords, write_geojson
from evaluations.data_collect import load_geojson


def test_reads_class_score_and_polygon(tmp_path):
    path = write_geojson(tmp_path / "a1.geojson",
                         [feature("vehicle-launcher", rect_coords(), score=0.8)])

    rows = load_geojson(path)

    assert len(rows) == 1
    assert rows[0]["class"] == "vehicle-launcher"
    assert rows[0]["score"] == 0.8
    assert rows[0]["geometry"].geom_type == "Polygon"
    assert rows[0]["geometry"].bounds[0] == pytest.approx(rect_coords()[0][0])


def test_ground_truth_without_score_gives_none(tmp_path):
    path = write_geojson(tmp_path / "a1.geojson", [feature("vehicle-armored")])

    assert load_geojson(path)[0]["score"] is None


def test_empty_feature_collection_is_valid(tmp_path):
    path = write_geojson(tmp_path / "a1.geojson", [])

    assert load_geojson(path) == []


def test_one_row_per_feature(tmp_path):
    path = write_geojson(tmp_path / "a1.geojson", [
        feature("vehicle-armored", rect_coords(), score=0.9),
        feature("vehicle-military", rect_coords(dx=0.001), score=0.4),
        feature("vehicle-launcher", rect_coords(dx=0.002), score=0.1),
    ])

    rows = load_geojson(path)

    assert [r["class"] for r in rows] == ["vehicle-armored", "vehicle-military", "vehicle-launcher"]


def test_missing_properties_raise_unknown_class(tmp_path):
    f = feature("vehicle-armored")
    f["properties"] = None
    path = write_geojson(tmp_path / "a1.geojson", [f])

    with pytest.raises(ValueError, match="classe inconnue"):
        load_geojson(path)


def test_unknown_class_raises(tmp_path):
    path = write_geojson(tmp_path / "a1.geojson", [feature("vehicle-tank", score=0.5)])

    with pytest.raises(ValueError, match="classe inconnue"):
        load_geojson(path)


def test_non_polygon_geometry_raises(tmp_path):
    point = {"type": "Point", "coordinates": [5.0, 45.0]}
    path = write_geojson(tmp_path / "a1.geojson", [feature("vehicle-armored", geometry=point)])

    with pytest.raises(ValueError, match="Polygon attendu"):
        load_geojson(path)


def test_not_a_feature_collection_raises(tmp_path):
    path = tmp_path / "a1.geojson"
    path.write_text(json.dumps(feature("vehicle-armored")), encoding="utf-8")

    with pytest.raises(ValueError, match="FeatureCollection attendue"):
        load_geojson(path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
