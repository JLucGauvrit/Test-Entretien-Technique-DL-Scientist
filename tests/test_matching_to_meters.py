"""Tests de `evaluations.matching.to_meters` (projection lon/lat -> mètres)."""

import math

import pytest
from shapely.geometry import Polygon, box

from evaluations.matching import M_PER_DEG_LAT, M_PER_DEG_LON, to_meters


def test_example_from_brief_bounds_in_meters():
    # Petit rectangle près de (5.0, 45.0) : 0.0001° de lon, 0.00005° de lat
    p = Polygon([(5.0, 45.0), (5.0001, 45.0), (5.0001, 45.00005), (5.0, 45.00005)])

    minx, miny, maxx, maxy = to_meters(p, 5.0, 45.0).bounds

    assert minx == pytest.approx(0.0, abs=1e-9)
    assert miny == pytest.approx(0.0, abs=1e-9)
    assert maxx == pytest.approx(7.87, abs=0.01)
    assert maxy == pytest.approx(5.53, abs=0.01)


def test_origin_maps_to_zero():
    # Polygone centré sur (lon0, lat0)
    p = box(4.9999, 44.9999, 5.0001, 45.0001)

    cx, cy = to_meters(p, 5.0, 45.0).centroid.coords[0]

    assert cx == pytest.approx(0.0, abs=1e-6)
    assert cy == pytest.approx(0.0, abs=1e-6)


def test_scale_at_equator_one_degree_lat_and_lon():
    # À l'équateur (lat0 = 0), 1° de lon et 1° de lat valent les constantes du module
    p = box(0.0, 0.0, 1.0, 1.0)

    minx, miny, maxx, maxy = to_meters(p, 0.0, 0.0).bounds

    assert maxx - minx == pytest.approx(M_PER_DEG_LON, rel=1e-9)
    assert maxy - miny == pytest.approx(M_PER_DEG_LAT, rel=1e-9)


def test_longitude_scale_shrinks_with_latitude():
    # Un degré de longitude à 60° de latitude vaut cos(60°) = 0.5 fois celui de l'équateur
    p = box(0.0, 60.0, 1.0, 60.5)

    minx, _, maxx, _ = to_meters(p, 0.0, 60.0).bounds

    expected = M_PER_DEG_LON * math.cos(math.radians(60.0))
    assert maxx - minx == pytest.approx(expected, rel=1e-9)


def test_area_matches_local_planar_approximation():
    # Carré de 0.001° de côté à 45° : aire attendue = largeur(m) x hauteur(m)
    lat0 = 45.0
    p = box(5.0, lat0, 5.001, lat0 + 0.001)

    area = to_meters(p, 5.0, lat0).area

    expected = (0.001 * M_PER_DEG_LON * math.cos(math.radians(lat0))) * (0.001 * M_PER_DEG_LAT)
    assert area == pytest.approx(expected, rel=1e-6)


def test_translation_in_lon_lat_does_not_change_meters_when_centered():
    # Même boîte relative au centre (lon0, lat0), placée ailleurs sur la Terre à même lat0 :
    # le résultat en mètres doit être identique.
    b1 = to_meters(box(5.0, 45.0, 5.001, 45.001), 5.0, 45.0).bounds
    b2 = to_meters(box(7.0, 45.0, 7.001, 45.001), 7.0, 45.0).bounds

    assert b1 == pytest.approx(b2, abs=1e-6)


def test_invalid_polygon_is_repaired():
    # Polygone en "nœud papillon" (auto-intersecté) : doit être rendu valide, aire non nulle
    bowtie = Polygon([(0.0, 0.0), (0.001, 0.001), (0.001, 0.0), (0.0, 0.001)])
    assert not bowtie.is_valid

    result = to_meters(bowtie, 0.0, 0.0)

    assert result.is_valid
    assert result.area > 0


def test_returns_geometry_with_same_number_of_vertices_for_valid_input():
    p = Polygon([(5.0, 45.0), (5.001, 45.0), (5.001, 45.001), (5.0, 45.001)])

    result = to_meters(p, 5.0, 45.0)

    assert result.geom_type == "Polygon"
    assert len(result.exterior.coords) == len(p.exterior.coords)


if __name__ == "__main__":
    # Permet de lancer ce fichier directement ("Run Python File") : sans cela,
    # python se contente de définir les fonctions de test et ne les exécute pas.
    raise SystemExit(pytest.main([__file__, "-v"]))
