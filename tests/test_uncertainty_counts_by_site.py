"""Tests de `evaluations.uncertainty._counts_by_site` (comptes d'un modèle, un site par ligne)."""

import numpy as np
import pytest

from builders import site_tables
from evaluations.uncertainty import COUNTS, _counts_by_site

L = "vehicle-launcher"


@pytest.fixture
def tables():
    return site_tables([
        # site, source, classe, trouvés, manqués, FP
        ("S1", "baseline", L, 1, 2, 1),
        ("S1", "candidate", L, 3, 0, 2),
        ("S2", "baseline", L, 0, 1, 0),
        ("S2", "candidate", L, 1, 0, 0),
    ])


def test_columns_are_tp_fp_found_n_gt():
    assert COUNTS == ["tp", "fp", "found", "n_gt"]


def test_one_row_per_site_in_requested_order(tables):
    counts = _counts_by_site(*tables, threshold=0.5, source="baseline", sites=np.array(["S2", "S1"]))

    np.testing.assert_array_equal(counts, [[0, 0, 0, 1],
                                           [1, 1, 1, 3]])


def test_only_the_requested_model_is_counted(tables):
    counts = _counts_by_site(*tables, threshold=0.5, source="candidate", sites=np.array(["S1", "S2"]))

    np.testing.assert_array_equal(counts, [[3, 2, 3, 3],
                                           [1, 0, 1, 1]])


def test_site_absent_from_tables_gives_zeros(tables):
    counts = _counts_by_site(*tables, threshold=0.5, source="baseline",
                             sites=np.array(["S1", "S9"]))

    np.testing.assert_array_equal(counts[1], [0, 0, 0, 0])


def test_threshold_is_applied(tables):
    # Toutes les prédictions ont le score 0.9 : au seuil 0.95 rien n'est gardé
    counts = _counts_by_site(*tables, threshold=0.95, source="candidate", sites=np.array(["S1"]))

    np.testing.assert_array_equal(counts, [[0, 0, 0, 3]])


def test_returns_float_array_of_shape_sites_by_counts(tables):
    counts = _counts_by_site(*tables, threshold=0.5, source="baseline", sites=np.array(["S1", "S2"]))

    assert counts.shape == (2, len(COUNTS))
    assert counts.dtype == float


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
