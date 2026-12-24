"""Tests de `metrics_at_threshold` avec un seuil par modèle ({"baseline": ..., "candidate": ...})."""

import pandas as pd
import pytest

from builders import matched_tables, site_tables
from evaluations.metrics import metrics_at_threshold
from evaluations.uncertainty import bootstrap_difference


def test_same_value_for_both_models_equals_a_single_threshold():
    predictions, ground_truth = matched_tables()

    single = metrics_at_threshold(predictions, ground_truth, 0.5)
    per_model = metrics_at_threshold(predictions, ground_truth, {"baseline": 0.5, "candidate": 0.5})

    pd.testing.assert_frame_equal(single, per_model)


def test_each_model_uses_its_own_threshold():
    predictions, ground_truth = matched_tables()

    out = metrics_at_threshold(predictions, ground_truth, {"baseline": 0.5, "candidate": 0.9})
    out = out.set_index(["source", "class"])

    # baseline inchangé par rapport au seuil commun 0.5
    expected_baseline = metrics_at_threshold(predictions, ground_truth, 0.5).set_index(["source", "class"])
    pd.testing.assert_series_equal(out.loc[("baseline", "vehicle-launcher")],
                                   expected_baseline.loc[("baseline", "vehicle-launcher")])
    # candidate launcher à 0.9 : seule la prédiction 0.95 (TP) reste
    launcher = out.loc[("candidate", "vehicle-launcher")]
    assert (launcher["tp"], launcher["fp"], launcher["found"]) == (1, 0, 1)
    assert launcher["recall"] == pytest.approx(0.25)


def test_missing_model_threshold_raises_instead_of_giving_zero_recall():
    with pytest.raises(ValueError, match="baseline"):
        metrics_at_threshold(*matched_tables(), {"candidate": 0.5})


def test_bootstrap_accepts_one_threshold_per_model():
    predictions, ground_truth = site_tables([
        ("S1", "baseline", "vehicle-launcher", 3, 1, 1), ("S1", "candidate", "vehicle-launcher", 4, 0, 2),
        ("S2", "baseline", "vehicle-launcher", 2, 2, 0), ("S2", "candidate", "vehicle-launcher", 3, 1, 1),
    ])
    thresholds = {"baseline": 0.5, "candidate": 0.5}

    out = bootstrap_difference(predictions, ground_truth, thresholds, n_bootstrap=200).set_index("metric")

    assert out.loc["recall", "baseline"] == pytest.approx(5 / 8)
    assert out.loc["recall", "candidate"] == pytest.approx(7 / 8)


def test_threshold_above_every_score_removes_one_model_only():
    predictions, ground_truth = site_tables([
        ("S1", "baseline", "vehicle-launcher", 3, 1, 1), ("S1", "candidate", "vehicle-launcher", 4, 0, 2),
    ])

    out = metrics_at_threshold(predictions, ground_truth, {"baseline": 0.5, "candidate": 0.99},
                               by=["source"]).set_index("source")

    assert out.loc["baseline", "tp"] == 3
    assert out.loc["candidate", "tp"] == 0
    assert out.loc["candidate", "recall"] == 0
