"""Tests de `evaluations.metrics.metrics_by_threshold` (métriques sur une série de seuils)."""

import numpy as np
import pandas as pd
import pytest

from builders import matched_tables
from evaluations.metrics import DEFAULT_THRESHOLDS, metrics_at_threshold, metrics_by_threshold


def test_default_thresholds_go_from_005_to_095():
    assert DEFAULT_THRESHOLDS[0] == pytest.approx(0.05)
    assert DEFAULT_THRESHOLDS[-1] == pytest.approx(0.95)
    assert len(DEFAULT_THRESHOLDS) == 19
    assert 0.5 in DEFAULT_THRESHOLDS  # le seuil de l'affirmation à vérifier doit y être


def test_one_block_per_threshold():
    predictions, ground_truth = matched_tables()
    thresholds = (0.25, 0.5, 0.75)

    out = metrics_by_threshold(predictions, ground_truth, thresholds)

    n_groups = len(metrics_at_threshold(predictions, ground_truth, 0.5))
    assert len(out) == len(thresholds) * n_groups
    assert sorted(out["threshold"].unique()) == list(thresholds)


def test_each_block_equals_metrics_at_threshold():
    predictions, ground_truth = matched_tables()

    out = metrics_by_threshold(predictions, ground_truth, (0.3, 0.6))

    for t in (0.3, 0.6):
        block = out[out["threshold"] == t].drop(columns="threshold").reset_index(drop=True)
        expected = metrics_at_threshold(predictions, ground_truth, t)
        pd.testing.assert_frame_equal(block, expected)


def test_recall_never_increases_with_threshold():
    out = metrics_by_threshold(*matched_tables())

    for _, curve in out[out["n_gt"] > 0].groupby(["source", "class"]):
        recall = curve.sort_values("threshold")["recall"].to_numpy()
        assert np.all(np.diff(recall) <= 1e-12)


def test_number_of_kept_predictions_never_increases_with_threshold():
    out = metrics_by_threshold(*matched_tables())

    for _, curve in out.groupby(["source", "class"]):
        kept = curve.sort_values("threshold")[["tp", "fp"]].sum(axis=1).to_numpy()
        assert np.all(np.diff(kept) <= 0)


def test_custom_grouping_is_passed_through():
    out = metrics_by_threshold(*matched_tables(), thresholds=(0.5,), by=["source"])

    assert set(out.columns) >= {"source", "threshold", "recall"}
    assert "class" not in out.columns
    assert len(out) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
