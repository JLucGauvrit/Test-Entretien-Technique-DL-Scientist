"""Tests de `evaluations.uncertainty.bootstrap_difference` (bootstrap apparié par site)."""

import numpy as np
import pandas as pd
import pytest

from builders import site_tables
from evaluations.metrics import metrics_at_threshold
from evaluations.uncertainty import bootstrap_difference

L, A = "vehicle-launcher", "vehicle-armored"
COLUMNS = ["metric", "baseline", "candidate", "delta", "delta_low", "delta_high", "p_delta_positive"]


def varied_tables():
    """6 sites aux résultats différents ; mêmes objets de vérité terrain pour les deux modèles."""
    rng = np.random.default_rng(0)
    spec = []
    for i in range(6):
        n_gt = int(rng.integers(2, 8))
        for source in ("baseline", "candidate"):
            found = int(rng.integers(0, n_gt + 1))
            spec.append((f"S{i}", source, L, found, n_gt - found, int(rng.integers(0, 4))))
    return site_tables(spec)


def by_metric(out):
    return out.set_index("metric")


def test_columns_and_one_row_per_metric():
    out = bootstrap_difference(*varied_tables(), threshold=0.5, n_bootstrap=50)

    assert list(out.columns) == COLUMNS
    assert list(out["metric"]) == ["recall", "precision"]


def test_observed_values_equal_pooled_metrics():
    predictions, ground_truth = varied_tables()

    out = by_metric(bootstrap_difference(predictions, ground_truth, 0.5, n_bootstrap=50))

    pooled = metrics_at_threshold(predictions, ground_truth, 0.5, by=["source"]).set_index("source")
    for metric in ("recall", "precision"):
        assert out.loc[metric, "baseline"] == pytest.approx(pooled.loc["baseline", metric])
        assert out.loc[metric, "candidate"] == pytest.approx(pooled.loc["candidate", metric])
        assert out.loc[metric, "delta"] == pytest.approx(
            pooled.loc["candidate", metric] - pooled.loc["baseline", metric])


def test_interval_is_ordered_and_contains_observed_delta():
    out = bootstrap_difference(*varied_tables(), threshold=0.5, n_bootstrap=500)

    assert (out["delta_low"] <= out["delta"]).all()
    assert (out["delta"] <= out["delta_high"]).all()
    assert out["p_delta_positive"].between(0, 1).all()


def test_same_seed_gives_same_result():
    tables = varied_tables()

    first = bootstrap_difference(*tables, threshold=0.5, n_bootstrap=200, seed=7)
    second = bootstrap_difference(*tables, threshold=0.5, n_bootstrap=200, seed=7)

    pd.testing.assert_frame_equal(first, second)


def test_different_seed_changes_only_the_interval():
    tables = varied_tables()

    a = bootstrap_difference(*tables, threshold=0.5, n_bootstrap=200, seed=1)
    b = bootstrap_difference(*tables, threshold=0.5, n_bootstrap=200, seed=2)

    pd.testing.assert_frame_equal(a[["baseline", "candidate", "delta"]],
                                  b[["baseline", "candidate", "delta"]])
    assert not a[["delta_low", "delta_high"]].equals(b[["delta_low", "delta_high"]])


def test_identical_models_give_zero_difference():
    spec = [(f"S{i}", source, L, i + 1, 2, i) for i in range(5) for source in ("baseline", "candidate")]

    out = bootstrap_difference(*site_tables(spec), threshold=0.5, n_bootstrap=200)

    assert (out["delta"] == 0).all()
    assert (out["delta_low"] == 0).all() and (out["delta_high"] == 0).all()
    assert (out["p_delta_positive"] == 0).all()


def test_candidate_better_on_every_site_gives_positive_interval():
    spec = []
    for i in range(5):
        spec.append((f"S{i}", "baseline", L, 1, 2, 2))   # rappel 1/3, précision 1/3
        spec.append((f"S{i}", "candidate", L, 3, 0, 0))  # rappel 1, précision 1

    out = by_metric(bootstrap_difference(*site_tables(spec), threshold=0.5, n_bootstrap=200))

    assert out.loc["recall", "delta"] == pytest.approx(2 / 3)
    assert out.loc["recall", "delta_low"] == pytest.approx(2 / 3)  # même écart sur chaque site
    assert out.loc["precision", "delta_low"] > 0
    assert (out["p_delta_positive"] == 1).all()


def test_paired_resampling_uses_the_same_sites_for_both_models():
    # Les sites sont très différents (2 ou 20 objets) mais le candidate trouve toujours
    # exactement un objet de plus que la baseline sur chaque site : un tirage apparié donne
    # toujours un écart > 0, alors que des tirages indépendants donneraient parfois < 0.
    spec = []
    for i, n_gt in enumerate([2, 20, 2, 20, 2, 20]):
        spec.append((f"S{i}", "baseline", L, n_gt // 2, n_gt - n_gt // 2, 0))
        spec.append((f"S{i}", "candidate", L, n_gt // 2 + 1, n_gt - n_gt // 2 - 1, 0))

    out = by_metric(bootstrap_difference(*site_tables(spec), threshold=0.5, n_bootstrap=500))

    assert out.loc["recall", "p_delta_positive"] == 1.0
    assert out.loc["recall", "delta_low"] > 0


def test_class_filter():
    spec = []
    for i in range(4):
        spec.append((f"S{i}", "baseline", L, 1, 3, 0))
        spec.append((f"S{i}", "candidate", L, 4, 0, 0))   # meilleur sur les lanceurs
        spec.append((f"S{i}", "baseline", A, 4, 0, 0))
        spec.append((f"S{i}", "candidate", A, 1, 3, 0))   # moins bon sur les blindés

    tables = site_tables(spec)
    launcher = by_metric(bootstrap_difference(*tables, 0.5, cls=L, n_bootstrap=100))
    armored = by_metric(bootstrap_difference(*tables, 0.5, cls=A, n_bootstrap=100))
    both = by_metric(bootstrap_difference(*tables, 0.5, n_bootstrap=100))

    assert launcher.loc["recall", "delta"] == pytest.approx(0.75)
    assert armored.loc["recall", "delta"] == pytest.approx(-0.75)
    assert both.loc["recall", "delta"] == pytest.approx(0.0)


def test_threshold_is_applied():
    predictions, ground_truth = varied_tables()

    out = by_metric(bootstrap_difference(predictions, ground_truth, threshold=0.95, n_bootstrap=50))

    # Toutes les prédictions ont le score 0.9 : plus rien n'est trouvé au seuil 0.95
    assert out.loc["recall", "baseline"] == 0
    assert out.loc["recall", "candidate"] == 0
    assert np.isnan(out.loc["precision", "baseline"])


def test_false_positives_on_sites_without_ground_truth_count_in_precision():
    # Régression : les sites étaient pris dans ground_truth seulement, donc les FP d'un site
    # sans objet de la classe étaient ignorés et la précision surestimée.
    predictions, ground_truth = site_tables([
        ("S1", "baseline", L, 2, 0, 0),
        ("S1", "candidate", L, 2, 0, 0),
    ])
    fp_only = site_tables([("S2", "baseline", L, 0, 0, 2), ("S2", "candidate", L, 0, 0, 2)])[0]
    predictions = pd.concat([predictions, fp_only], ignore_index=True)

    out = by_metric(bootstrap_difference(predictions, ground_truth, 0.5, n_bootstrap=50))

    assert out.loc["precision", "baseline"] == pytest.approx(0.5)  # 2 TP, 2 FP
    assert out.loc["recall", "baseline"] == pytest.approx(1.0)     # le site sans objet ne change pas le rappel


def test_class_filter_keeps_false_positives_of_sites_without_that_class():
    # S2 a des blindés mais aucun lanceur ; ses 2 FP lanceurs doivent compter pour cls=L
    predictions, ground_truth = site_tables([
        ("S1", "baseline", L, 2, 0, 0), ("S1", "candidate", L, 2, 0, 0),
        ("S2", "baseline", A, 1, 0, 0), ("S2", "candidate", A, 1, 0, 0),
    ])
    fp_only = site_tables([("S2", "baseline", L, 0, 0, 2), ("S2", "candidate", L, 0, 0, 2)])[0]
    predictions = pd.concat([predictions, fp_only], ignore_index=True)

    out = by_metric(bootstrap_difference(predictions, ground_truth, 0.5, cls=L, n_bootstrap=50))

    pooled = metrics_at_threshold(predictions[predictions["class"] == L],
                                  ground_truth[ground_truth["class"] == L], 0.5, by=["source"])
    assert out.loc["precision", "baseline"] == pytest.approx(0.5)
    assert out.loc["precision", "baseline"] == pytest.approx(
        pooled.set_index("source").loc["baseline", "precision"])


def test_undefined_draws_are_ignored_in_p_delta_positive():
    # Régression : S2 n'a que des objets manqués, sans prédiction. Un tirage qui ne contient
    # que S2 n'a pas de précision ; il comptait comme « candidate pas meilleur ».
    tables = site_tables([
        ("S1", "baseline", L, 1, 1, 1), ("S1", "candidate", L, 2, 0, 0),
        ("S2", "baseline", L, 0, 1, 0), ("S2", "candidate", L, 0, 1, 0),
    ])

    out = by_metric(bootstrap_difference(*tables, threshold=0.5, n_bootstrap=200))

    assert out.loc["precision", "p_delta_positive"] == 1.0


def test_p_delta_positive_is_nan_when_no_draw_is_defined():
    out = by_metric(bootstrap_difference(*varied_tables(), threshold=0.95, n_bootstrap=50))

    assert np.isnan(out.loc["precision", "p_delta_positive"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
