"""Tests de `evaluations.metrics.metrics_at_threshold` (TP, FP, FN, rappel, précision à un seuil)."""

import math

import pandas as pd
import pytest

from builders import matched_tables
from evaluations.metrics import metrics_at_threshold

L, A, M = "vehicle-launcher", "vehicle-armored", "vehicle-military"


@pytest.fixture
def at_half():
    out = metrics_at_threshold(*matched_tables(), threshold=0.5)
    return out.set_index(["source", "class"])


def test_counts_and_metrics_match_hand_computation(at_half):
    row = at_half.loc[("baseline", L)]
    assert (row["n_gt"], row["found"], row["tp"], row["fp"], row["fn"]) == (4, 2, 2, 1, 2)
    assert row["recall"] == pytest.approx(0.5)
    assert row["precision"] == pytest.approx(2 / 3)

    row = at_half.loc[("candidate", L)]
    assert (row["n_gt"], row["found"], row["tp"], row["fp"], row["fn"]) == (4, 3, 3, 1, 1)
    assert row["recall"] == pytest.approx(0.75)
    assert row["precision"] == pytest.approx(0.75)


def test_f1_combines_recall_and_precision(at_half):
    # baseline : 2PR / (P + R) avec P = 2/3 et R = 1/2 ; candidate : P = R = 0.75
    assert at_half.loc[("baseline", L), "f1"] == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))
    assert at_half.loc[("candidate", L), "f1"] == pytest.approx(0.75)
    # objets jamais détectés, ou seulement des fausses alertes : 0, pas NaN
    assert at_half.loc[("baseline", A), "f1"] == 0.0
    assert at_half.loc[("baseline", M), "f1"] == 0.0


def test_one_row_per_group_present_in_either_table(at_half):
    assert set(at_half.index) == {("baseline", L), ("baseline", A), ("baseline", M),
                                  ("candidate", L), ("candidate", A)}


def test_group_without_predictions_has_undefined_precision(at_half):
    row = at_half.loc[("baseline", A)]
    assert (row["tp"], row["fp"], row["fn"]) == (0, 0, 1)
    assert row["recall"] == 0.0
    assert math.isnan(row["precision"])


def test_group_without_ground_truth_has_undefined_recall(at_half):
    row = at_half.loc[("baseline", M)]
    assert (row["n_gt"], row["fp"]) == (0, 1)
    assert math.isnan(row["recall"])
    assert row["precision"] == 0.0


def test_score_equal_to_threshold_is_kept():
    out = metrics_at_threshold(*matched_tables(), threshold=0.6).set_index(["source", "class"])
    # baseline launcher : 0.9 et 0.6 trouvés (0.6 >= 0.6), FP 0.7 gardé
    assert out.loc[("baseline", L), "found"] == 2
    assert out.loc[("baseline", L), "tp"] == 2
    # candidate launcher : le FP à 0.6 est gardé
    assert out.loc[("candidate", L), "fp"] == 1


def test_threshold_zero_keeps_every_prediction():
    predictions, ground_truth = matched_tables()
    out = metrics_at_threshold(predictions, ground_truth, threshold=0.0)

    assert out["tp"].sum() + out["fp"].sum() == len(predictions)
    assert out["found"].sum() == ground_truth["matched_score"].notna().sum()


def test_threshold_above_every_score_gives_zero_recall():
    out = metrics_at_threshold(*matched_tables(), threshold=0.99)

    assert (out["found"] == 0).all()
    assert (out["tp"] + out["fp"] == 0).all()
    assert out.loc[out["n_gt"] > 0, "recall"].eq(0).all()
    assert out["precision"].isna().all()


def test_counts_are_consistent(at_half):
    assert (at_half["fn"] == at_half["n_gt"] - at_half["found"]).all()
    assert (at_half["fn"] >= 0).all()
    assert (at_half[["n_gt", "found", "tp", "fp", "fn"]].dtypes == "int64").all()


def test_custom_grouping_columns():
    predictions, ground_truth = matched_tables()
    out = metrics_at_threshold(predictions, ground_truth, threshold=0.5, by=["source"])

    assert list(out.columns[:1]) == ["source"]
    baseline = out.set_index("source").loc["baseline"]
    assert (baseline["n_gt"], baseline["found"], baseline["tp"], baseline["fp"]) == (5, 2, 2, 2)


def test_grouping_by_any_shared_column():
    predictions, ground_truth = matched_tables()
    predictions = predictions.assign(site_id="S1")
    ground_truth = ground_truth.assign(site_id="S1")

    out = metrics_at_threshold(predictions, ground_truth, 0.5, by=["site_id", "source"])

    assert len(out) == 2
    assert out["n_gt"].sum() == len(ground_truth)


def test_empty_tables_give_empty_result():
    predictions, ground_truth = matched_tables()
    out = metrics_at_threshold(predictions.iloc[:0], ground_truth.iloc[:0], 0.5)

    assert len(out) == 0
    assert {"recall", "precision"} <= set(out.columns)


def test_inputs_are_not_modified():
    predictions, ground_truth = matched_tables()
    p_before, g_before = predictions.copy(), ground_truth.copy()

    metrics_at_threshold(predictions, ground_truth, 0.5)

    pd.testing.assert_frame_equal(predictions, p_before)
    pd.testing.assert_frame_equal(ground_truth, g_before)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
