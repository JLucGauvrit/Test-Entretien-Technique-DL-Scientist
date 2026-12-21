"""Incertitude des métriques : bootstrap apparié par site.

Pourquoi par site : les acquisitions d'un même site ne sont pas indépendantes, donc on
rééchantillonne des sites entiers (avec remise), pas des images ni des objets.
Pourquoi apparié : baseline et candidate sont évalués sur les MÊMES sites tirés, ce qui
donne l'incertitude de la différence, et non celle de chaque modèle séparément.
La graine est fixe : même entrée, même résultat.
"""

import numpy as np
import pandas as pd

from .metrics import metrics_at_threshold

N_BOOTSTRAP = 2000
SEED = 42
ALPHA = 0.05  # intervalle à 95 %
COUNTS = ["tp", "fp", "found", "n_gt"]


def _counts_by_site(predictions, ground_truth, threshold, source, sites) -> np.ndarray:
    """Tableau (n_sites, 4) des comptes tp, fp, found, n_gt d'un modèle, un site par ligne."""
    per_site = metrics_at_threshold(predictions, ground_truth, threshold, by=["site_id", "source"])
    one = per_site[per_site["source"] == source].set_index("site_id")
    return one.reindex(sites)[COUNTS].fillna(0).to_numpy(dtype=float)


def _recall_precision(sums: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rappel et précision à partir de comptes sommés (n_tirages, 4) ou (4,)."""
    tp, fp, found, n_gt = (sums[..., i] for i in range(4))
    with np.errstate(divide="ignore", invalid="ignore"):
        return found / n_gt, tp / (tp + fp)


def bootstrap_difference(predictions: pd.DataFrame, ground_truth: pd.DataFrame,
                         threshold: float | dict[str, float], cls: str | None = None,
                         n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED) -> pd.DataFrame:
    """Rappel et précision de chaque modèle et de la différence, avec intervalle à 95 %.

    cls : restreint à une classe (ex. "vehicle-launcher"), None = toutes les classes.
    Colonnes : metric, baseline, candidate, delta, delta_low, delta_high, p_delta_positive
    (p_delta_positive = part des tirages où le candidate est meilleur).
    """
    if cls is not None:
        predictions = predictions[predictions["class"] == cls]
        ground_truth = ground_truth[ground_truth["class"] == cls]

    # Sites avec au moins un objet OU une prédiction : un site sans objet de la classe
    # peut quand même avoir des faux positifs, qui doivent compter dans la précision.
    sites = np.sort(pd.concat([ground_truth["site_id"], predictions["site_id"]]).unique())
    base = _counts_by_site(predictions, ground_truth, threshold, "baseline", sites)
    cand = _counts_by_site(predictions, ground_truth, threshold, "candidate", sites)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sites), size=(n_bootstrap, len(sites)))  # sites tirés avec remise

    base_obs = _recall_precision(base.sum(axis=0))
    cand_obs = _recall_precision(cand.sum(axis=0))
    base_boot = _recall_precision(base[draws].sum(axis=1))
    cand_boot = _recall_precision(cand[draws].sum(axis=1))

    rows = []
    for i, metric in enumerate(("recall", "precision")):
        delta = cand_boot[i] - base_boot[i]
        rows.append({
            "metric": metric,
            "baseline": base_obs[i],
            "candidate": cand_obs[i],
            "delta": cand_obs[i] - base_obs[i],
            "delta_low": np.nanpercentile(delta, 100 * ALPHA / 2),
            "delta_high": np.nanpercentile(delta, 100 * (1 - ALPHA / 2)),
            "p_delta_positive": float(np.nanmean(delta > 0)),
        })
    return pd.DataFrame(rows)
