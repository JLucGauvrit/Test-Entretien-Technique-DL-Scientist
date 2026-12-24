"""Tests de `evaluations.calibration` (part de détections correctes par tranche de score)."""

import pandas as pd
import pytest

from builders import matched_tables
from evaluations.calibration import ALL_CLASSES, calibration_table


def predictions_of(scores, is_tp, cls="vehicle-launcher"):
    return pd.DataFrame({"source": "baseline", "class": cls, "score": scores, "is_tp": is_tp})


def test_share_of_correct_detections_in_a_bin():
    out = calibration_table(predictions_of([0.52, 0.54, 0.56, 0.58], [True, False, False, False]))

    row = out[out["class"] == ALL_CLASSES].iloc[0]
    assert row["bin_start"] == pytest.approx(0.5)
    assert (row["n"], row["tp"]) == (4, 1)
    assert row["precision"] == pytest.approx(0.25)
    assert row["mean_score"] == pytest.approx(0.55)


def test_bin_edges():
    # borne basse incluse (0.3, 0.6, 0.7 : valeurs sensibles aux arrondis), 1.0 dans la dernière
    out = calibration_table(predictions_of([0.0, 0.3, 0.6, 0.7, 1.0], [True] * 5))

    assert list(out[out["class"] == ALL_CLASSES]["bin_start"]) == pytest.approx([0.0, 0.3, 0.6, 0.7, 0.9])


def test_every_prediction_is_counted_once_per_block():
    predictions, _ = matched_tables()

    out = calibration_table(predictions)

    is_all = out["class"] == ALL_CLASSES
    assert out[is_all]["n"].sum() == out[~is_all]["n"].sum() == len(predictions)
    assert out[is_all]["tp"].sum() == predictions["is_tp"].sum()


def test_empty_bins_are_absent():
    out = calibration_table(predictions_of([0.15, 0.95], [False, True]))

    assert (out["n"] > 0).all()
    assert len(out[out["class"] == ALL_CLASSES]) == 2
