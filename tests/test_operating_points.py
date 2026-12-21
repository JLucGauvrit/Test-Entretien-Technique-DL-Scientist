"""Tests de `evaluations.operating_points` (courbes, seuils équivalents, histogrammes de scores)."""

import math

import numpy as np
import pandas as pd
import pytest

from builders import matched_tables
from evaluations.metrics import metrics_at_threshold
from evaluations.operating_points import (ALL_CLASSES, CRITERIA, FINE_THRESHOLDS, equivalent_thresholds,
                                          score_histograms, threshold_curves)


def curve_rows(source, thresholds, recall, precision, fp, cls="all"):
    return pd.DataFrame({"source": source, "class": cls, "threshold": thresholds, "recall": recall,
                         "precision": precision, "fp": fp, "tp": np.round(np.array(recall) * 100)})


@pytest.fixture
def curves():
    """Le candidate a les mêmes performances que le baseline, mais avec des scores décalés de +0.2."""
    t = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    recall = [0.80, 0.78, 0.75, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20]
    precision = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    fp = [80, 64, 50, 38, 26, 17, 10, 5, 2]
    shift = 2  # 0.2 = deux pas de grille
    cand = lambda values, fill: [fill] * shift + values[:-shift]
    return pd.concat([
        curve_rows("baseline", t, recall, precision, fp),
        curve_rows("candidate", t, cand(recall, 0.82), cand(precision, 0.45), cand(fp, 95)),
    ], ignore_index=True)


def test_fine_grid_contains_production_threshold():
    assert 0.5 in FINE_THRESHOLDS
    assert FINE_THRESHOLDS[0] == pytest.approx(0.01) and FINE_THRESHOLDS[-1] == pytest.approx(0.99)


def test_one_row_per_class_and_criterion(curves):
    out = equivalent_thresholds(curves, 0.5)

    assert list(out["criterion"]) == list(CRITERIA)
    assert (out["class"] == "all").all()


def test_score_shift_is_recovered(curves):
    out = equivalent_thresholds(curves, 0.5).set_index("criterion")

    # mêmes performances décalées de +0.2 : chaque critère retrouve le seuil 0.7
    for criterion in ("same_fp", "same_precision", "same_recall"):
        assert out.loc[criterion, "threshold"] == pytest.approx(0.7)
        assert out.loc[criterion, "recall"] == pytest.approx(out.loc[criterion, "recall_reference"])
    # au même seuil, le candidate semble meilleur en rappel... avec plus de fausses alertes
    same = out.loc["same_threshold"]
    assert same["recall"] > same["recall_reference"] and same["fp"] > same["fp_reference"]


def test_reference_threshold_snaps_to_nearest_grid_value(curves):
    out = equivalent_thresholds(curves, 0.52)

    assert (out["reference_threshold"] == 0.5).all()


def test_unreachable_criterion_gives_nan(curves):
    curves = curves.copy()
    is_candidate = curves["source"] == "candidate"
    curves.loc[is_candidate, "recall"] = 0.1  # le candidate n'atteint jamais le rappel du baseline

    out = equivalent_thresholds(curves, 0.5).set_index("criterion")

    assert math.isnan(out.loc["same_recall", "threshold"])
    assert math.isnan(out.loc["same_recall", "recall"])


def test_threshold_curves_add_an_all_classes_block():
    predictions, ground_truth = matched_tables()

    out = threshold_curves(predictions, ground_truth, thresholds=(0.5,))

    overall = out[out["class"] == ALL_CLASSES].set_index("source")
    expected = metrics_at_threshold(predictions, ground_truth, 0.5, by=["source"]).set_index("source")
    assert overall["tp"].to_dict() == expected["tp"].to_dict()
    assert overall["recall"].to_dict() == pytest.approx(expected["recall"].to_dict(), nan_ok=True)
    assert set(out["class"]) == {ALL_CLASSES, "vehicle-launcher", "vehicle-armored", "vehicle-military"}


def test_score_histograms_count_every_prediction():
    predictions, _ = matched_tables()

    out = score_histograms(predictions)

    assert out["count"].sum() == len(predictions)
    assert set(out["status"]) == {"TP", "FP"}
    tp = out[out["status"] == "TP"]["count"].sum()
    assert tp == predictions["is_tp"].sum()


def test_score_of_one_falls_in_last_bin():
    predictions = pd.DataFrame({"source": ["baseline"] * 2, "class": ["vehicle-launcher"] * 2,
                                "score": [1.0, 0.0], "is_tp": [True, False]})

    out = score_histograms(predictions, bin_width=0.1)

    assert sorted(out["bin_start"]) == [0.0, pytest.approx(0.9)]
