"""Tests de `evaluations.matching.match_group` (appariement glouton, une acquisition/source/classe)."""

import math

import pandas as pd
import pytest
from shapely.geometry import box

from evaluations.matching import match_group


def make_gt(*geoms):
    return pd.DataFrame({"geometry": list(geoms)})


def make_pred(scores, geoms):
    return pd.DataFrame({"score": list(scores), "geometry": list(geoms)})


def test_example_from_brief():
    gt = make_gt(box(0, 0, 4, 2), box(10, 0, 14, 2))                       # A, B
    pred = make_pred([0.9, 0.8, 0.6],
                     [box(0, 0, 4, 2), box(0.5, 0, 4.5, 2), box(20, 0, 24, 2)])

    p, g = match_group(pred, gt, 0.5)

    assert list(p["score"]) == [0.9, 0.8, 0.6]
    assert list(p["is_tp"]) == [True, False, False]
    # A est déjà prise par la prédiction 0.9 : la 0.8 ne peut plus la réclamer (IoU 0 avec B)
    assert list(p["iou"]) == pytest.approx([1.0, 0.0, 0.0])
    assert g["matched_score"].iloc[0] == 0.9
    assert math.isnan(g["matched_score"].iloc[1])


def test_predictions_are_processed_by_decreasing_score():
    # Deux prédictions identiques, la moins bien notée est listée en premier :
    # c'est la mieux notée qui doit obtenir la vérité terrain.
    gt = make_gt(box(0, 0, 4, 2))
    pred = make_pred([0.5, 0.9], [box(0, 0, 4, 2), box(0, 0, 4, 2)])

    p, g = match_group(pred, gt, 0.5)

    assert list(p["score"]) == [0.9, 0.5]
    assert list(p["is_tp"]) == [True, False]
    assert g["matched_score"].iloc[0] == 0.9


def test_each_ground_truth_is_matched_at_most_once():
    gt = make_gt(box(0, 0, 4, 2))
    pred = make_pred([0.9, 0.8, 0.7], [box(0, 0, 4, 2)] * 3)

    p, _ = match_group(pred, gt, 0.5)

    assert p["is_tp"].sum() == 1
    assert len(p) == 3


def test_prediction_picks_best_overlapping_free_ground_truth():
    gt = make_gt(box(0, 0, 4, 2), box(1, 0, 5, 2))
    pred = make_pred([0.9], [box(1, 0, 5, 2)])      # IoU 1.0 avec la 2e, 3/5 avec la 1re

    p, g = match_group(pred, gt, 0.5)

    assert list(p["is_tp"]) == [True]
    assert p["iou"].iloc[0] == pytest.approx(1.0)
    assert math.isnan(g["matched_score"].iloc[0])
    assert g["matched_score"].iloc[1] == 0.9


def test_iou_equal_to_threshold_counts_as_true_positive():
    gt = make_gt(box(0, 0, 4, 2))
    pred = make_pred([0.9], [box(0, 0, 2, 2)])      # IoU = 4 / 8 = 0.5 exactement

    p_at, _ = match_group(pred, gt, 0.5)
    p_above, _ = match_group(pred, gt, 0.51)

    assert list(p_at["is_tp"]) == [True]
    assert list(p_above["is_tp"]) == [False]


def test_false_positive_does_not_consume_ground_truth():
    # La 1re prédiction (IoU 0.25 < 0.5) est un FP et ne doit pas "prendre" la vérité terrain
    gt = make_gt(box(0, 0, 4, 2))
    pred = make_pred([0.9, 0.8], [box(0, 0, 1, 2), box(0, 0, 4, 2)])

    p, g = match_group(pred, gt, 0.5)

    assert list(p["is_tp"]) == [False, True]
    assert g["matched_score"].iloc[0] == 0.8


def test_one_row_per_prediction_and_per_ground_truth():
    gt = make_gt(box(0, 0, 4, 2), box(10, 0, 14, 2), box(30, 0, 34, 2))
    pred = make_pred([0.9, 0.8, 0.7, 0.6, 0.5], [box(0, 0, 4, 2)] * 5)

    p, g = match_group(pred, gt, 0.5)

    assert len(p) == 5
    assert len(g) == 3


def test_no_predictions():
    gt = make_gt(box(0, 0, 4, 2))
    pred = make_pred([], [])

    p, g = match_group(pred, gt, 0.5)

    assert len(p) == 0
    assert {"iou", "is_tp"} <= set(p.columns)
    assert g["matched_score"].isna().all()


@pytest.mark.parametrize("n_pred, n_gt", [(0, 1), (2, 0), (0, 0), (2, 1)])
def test_output_columns_have_numeric_types_even_when_empty(n_pred, n_gt):
    # Régression : avec 0 prédiction, is_tp n'était pas booléen et cassait les métriques
    gt = make_gt(*[box(0, 0, 4, 2)] * n_gt)
    pred = make_pred([0.9] * n_pred, [box(0, 0, 4, 2)] * n_pred)

    p, g = match_group(pred, gt, 0.5)

    assert p["is_tp"].dtype == bool
    assert p["iou"].dtype == float
    assert g["matched_score"].dtype == float


def test_no_ground_truth_makes_every_prediction_a_false_positive():
    gt = make_gt()
    pred = make_pred([0.9, 0.8], [box(0, 0, 4, 2), box(10, 0, 14, 2)])

    p, g = match_group(pred, gt, 0.5)

    assert list(p["is_tp"]) == [False, False]
    assert list(p["iou"]) == [0.0, 0.0]
    assert len(g) == 0


def test_inputs_are_not_modified():
    gt = make_gt(box(0, 0, 4, 2))
    pred = make_pred([0.9], [box(0, 0, 4, 2)])

    match_group(pred, gt, 0.5)

    assert list(pred.columns) == ["score", "geometry"]
    assert list(gt.columns) == ["geometry"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
