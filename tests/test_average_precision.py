"""Tests de `evaluations.average_precision` (AP par classe et mAP)."""

import math

import numpy as np
import pytest

from builders import matched_tables
from evaluations.average_precision import MEAN_AP, average_precision, average_precision_table


def test_perfect_ranking_gives_one():
    assert average_precision([0.9, 0.8, 0.1], [True, True, False], n_gt=2) == pytest.approx(1.0)


def test_value_computed_by_hand():
    # TP, FP, TP pour 2 objets : précision 1 jusqu'au rappel 0.5, puis 2/3 jusqu'à 1
    assert average_precision([0.9, 0.8, 0.7], [True, False, True], 2) == pytest.approx(0.5 + 0.5 * 2 / 3)


def test_precision_is_made_non_increasing():
    # FP puis deux TP : la précision remonte de 1/2 à 2/3, on garde 2/3 partout
    assert average_precision([0.9, 0.8, 0.7], [False, True, True], 2) == pytest.approx(2 / 3)


def test_missed_objects_lower_the_ap():
    assert average_precision([0.9], [True], n_gt=4) == pytest.approx(0.25)


def test_only_the_order_of_scores_matters():
    scores, is_tp = np.array([0.9, 0.6, 0.5, 0.2]), [True, False, True, True]

    assert average_precision(scores ** 3, is_tp, 5) == pytest.approx(average_precision(scores, is_tp, 5))


def test_tied_scores_do_not_depend_on_row_order():
    first = average_precision([0.5, 0.5], [True, False], 1)
    second = average_precision([0.5, 0.5], [False, True], 1)

    assert first == second == pytest.approx(0.5)


def test_undefined_and_empty_cases():
    assert math.isnan(average_precision([0.9], [False], n_gt=0))  # aucun objet : non défini
    assert average_precision([], [], n_gt=3) == 0.0               # objets jamais détectés


def test_table_has_ap_per_class_and_their_mean():
    predictions, ground_truth = matched_tables()

    ap = average_precision_table(predictions, ground_truth).set_index(["source", "class"])["ap"]

    # candidate, lanceurs : TP TP FP TP TP pour 4 objets -> 0.5 x 1 + 0.5 x 4/5
    assert ap["candidate", "vehicle-launcher"] == pytest.approx(0.9)
    assert ap["candidate", "vehicle-armored"] == pytest.approx(1.0)
    assert ap["candidate", MEAN_AP] == pytest.approx(0.95)
    # baseline : blindés jamais détectés (0), militaires sans objet (NaN, hors moyenne)
    assert ap["baseline", "vehicle-armored"] == 0.0
    assert math.isnan(ap["baseline", "vehicle-military"])
    assert ap["baseline", MEAN_AP] == pytest.approx(ap["baseline", "vehicle-launcher"] / 2)
