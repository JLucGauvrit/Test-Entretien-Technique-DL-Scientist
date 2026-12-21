"""Tests de `evaluations.metrics.compare_models` (baseline et candidate côte à côte)."""

import pandas as pd
import pytest

from builders import matched_tables
from evaluations.metrics import compare_models, metrics_at_threshold, metrics_by_threshold

L, A = "vehicle-launcher", "vehicle-armored"


def test_columns_and_one_row_per_key():
    out = compare_models(metrics_by_threshold(*matched_tables(), thresholds=(0.3, 0.5)))

    assert list(out.columns) == [
        "class", "threshold",
        "recall_baseline", "recall_candidate", "recall_delta",
        "precision_baseline", "precision_candidate", "precision_delta",
    ]
    assert not out.duplicated(["class", "threshold"]).any()


def test_delta_is_candidate_minus_baseline():
    out = compare_models(metrics_by_threshold(*matched_tables(), thresholds=(0.5,)))
    launcher = out.set_index("class").loc[L]

    assert launcher["recall_baseline"] == pytest.approx(0.5)
    assert launcher["recall_candidate"] == pytest.approx(0.75)
    assert launcher["recall_delta"] == pytest.approx(0.25)
    assert launcher["precision_delta"] == pytest.approx(0.75 - 2 / 3)


def test_negative_delta_when_candidate_is_worse():
    predictions, ground_truth = matched_tables()
    swapped = {"baseline": "candidate", "candidate": "baseline"}
    predictions["source"] = predictions["source"].map(swapped)
    ground_truth["source"] = ground_truth["source"].map(swapped)

    out = compare_models(metrics_by_threshold(predictions, ground_truth, thresholds=(0.5,)))

    assert out.set_index("class").loc[L, "recall_delta"] == pytest.approx(-0.25)


def test_custom_keys_with_a_single_threshold_table():
    table = metrics_at_threshold(*matched_tables(), threshold=0.5)

    out = compare_models(table, keys=("class",))

    assert out.set_index("class").loc[A, "recall_delta"] == pytest.approx(1.0)


def test_identical_models_give_zero_delta():
    predictions, ground_truth = matched_tables()
    cand_p = predictions[predictions["source"] == "candidate"]
    cand_g = ground_truth[ground_truth["source"] == "candidate"]
    predictions = pd.concat([cand_p, cand_p.assign(source="baseline")])
    ground_truth = pd.concat([cand_g, cand_g.assign(source="baseline")])

    out = compare_models(metrics_by_threshold(predictions, ground_truth, thresholds=(0.3, 0.5)))

    assert (out["recall_delta"] == 0).all()
    assert (out["precision_delta"] == 0).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
