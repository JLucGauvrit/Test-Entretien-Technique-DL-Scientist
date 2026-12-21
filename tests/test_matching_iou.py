"""Tests de `evaluations.matching.iou` (intersection sur union, polygones en mètres)."""

import pytest
from shapely.geometry import Polygon, box

from evaluations.matching import iou


def test_identical_boxes_give_one():
    assert iou(box(0, 0, 4, 2), box(0, 0, 4, 2)) == pytest.approx(1.0)


def test_half_overlap_gives_one_third():
    # Intersection = 2x2 = 4, union = 8 + 8 - 4 = 12 -> 1/3
    assert iou(box(0, 0, 4, 2), box(2, 0, 6, 2)) == pytest.approx(1 / 3)


def test_disjoint_boxes_give_zero():
    assert iou(box(0, 0, 1, 1), box(5, 5, 6, 6)) == 0.0


def test_touching_edge_gives_zero():
    # Les boîtes partagent un côté : intersection d'aire nulle
    assert iou(box(0, 0, 1, 1), box(1, 0, 2, 1)) == 0.0


def test_contained_box_gives_area_ratio():
    # Petite boîte (aire 4) entièrement dans la grande (aire 16) -> 4/16
    assert iou(box(1, 1, 3, 3), box(0, 0, 4, 4)) == pytest.approx(0.25)


def test_is_symmetric():
    a, b = box(0, 0, 4, 2), box(1, 1, 5, 4)
    assert iou(a, b) == pytest.approx(iou(b, a))


def test_rotated_polygon_inscribed_in_square():
    # Losange (carré tourné à 45°) inscrit dans [-1, 1]² : aire 2 contre 4 -> 0.5
    diamond = Polygon([(1, 0), (0, 1), (-1, 0), (0, -1)])
    assert iou(diamond, box(-1, -1, 1, 1)) == pytest.approx(0.5)


def test_result_is_between_zero_and_one():
    value = iou(box(0, 0, 3, 3), box(2, 2, 5, 5))
    assert 0.0 <= value <= 1.0


def test_both_empty_polygons_give_zero_without_error():
    # Union d'aire nulle : pas de division par zéro, on renvoie 0.0
    assert iou(Polygon(), Polygon()) == 0.0


def test_one_empty_polygon_gives_zero():
    assert iou(Polygon(), box(0, 0, 1, 1)) == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
