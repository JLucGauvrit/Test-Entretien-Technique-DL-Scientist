"""Tests de `evaluations.uncertainty._recall_precision` (rappel et précision depuis des comptes)."""

import warnings

import numpy as np
import pytest

from evaluations.uncertainty import _recall_precision


def test_single_vector_of_counts():
    # colonnes : tp, fp, found, n_gt
    recall, precision = _recall_precision(np.array([3.0, 1.0, 2.0, 4.0]))

    assert recall == pytest.approx(0.5)
    assert precision == pytest.approx(0.75)


def test_one_value_per_bootstrap_draw():
    sums = np.array([[3.0, 1.0, 2.0, 4.0],
                     [1.0, 1.0, 4.0, 4.0],
                     [0.0, 2.0, 0.0, 5.0]])

    recall, precision = _recall_precision(sums)

    assert recall.shape == precision.shape == (3,)
    np.testing.assert_allclose(recall, [0.5, 1.0, 0.0])
    np.testing.assert_allclose(precision, [0.75, 0.5, 0.0])


def test_zero_denominator_gives_nan_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        recall, precision = _recall_precision(np.array([0.0, 0.0, 0.0, 0.0]))

    assert np.isnan(recall)
    assert np.isnan(precision)


def test_recall_uses_found_and_precision_uses_tp():
    # found et tp ne sont pas interchangeables : on vérifie que chaque métrique lit la bonne colonne
    recall, precision = _recall_precision(np.array([1.0, 3.0, 2.0, 2.0]))

    assert recall == pytest.approx(1.0)        # found / n_gt = 2 / 2
    assert precision == pytest.approx(0.25)    # tp / (tp + fp) = 1 / 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
