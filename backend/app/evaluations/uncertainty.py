"""Incertitude des métriques : bootstrap apparié par site.

Pourquoi par site : les acquisitions d'un même site ne sont pas indépendantes, donc on
rééchantillonne des sites entiers (avec remise), pas des images ni des objets.

Pourquoi apparié : baseline et candidate sont évalués sur les MÊMES sites tirés, ce qui
donne l'incertitude de la différence, et non celle de chaque modèle séparément.

La graine est fixe : même entrée, même résultat.

@var N_BOOTSTRAP: nombre de tirages par défaut.
@var SEED: graine du générateur aléatoire par défaut.
@var ALPHA: risque de l'intervalle (0,05 = intervalle à 95 %).
@var COUNTS: comptes additionnés par site, dans l'ordre des colonnes des tableaux numpy.
"""

import numpy as np
import pandas as pd

from .metrics import metrics_at_threshold

N_BOOTSTRAP = 2000
SEED = 42
ALPHA = 0.05  # intervalle à 95 %
COUNTS = ["tp", "fp", "found", "n_gt"]


def _counts_by_site(predictions, ground_truth, threshold, source, sites) -> np.ndarray:
    """Comptes d'un modèle, un site par ligne.

    Le rappel et la précision d'un tirage se calculent sur des comptes additionnés : garder
    les comptes par site évite de reparcourir les détections à chaque tirage.

    @param predictions: table des prédictions appariées.
    @param ground_truth: table de vérité terrain appariée.
    @param threshold: seuil commun ou dict source -> seuil.
    @param source: modèle voulu, C{baseline} ou C{candidate}.
    @param sites: sites à renvoyer, dans cet ordre.
    @return: tableau (n_sites, 4) des comptes L{COUNTS} ; un site sans donnée vaut 0 partout.
    """
    per_site = metrics_at_threshold(predictions, ground_truth, threshold, by=["site_id", "source"])
    one = per_site[per_site["source"] == source].set_index("site_id")
    return one.reindex(sites)[COUNTS].fillna(0).to_numpy(dtype=float)


def _recall_precision(sums: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rappel et précision à partir de comptes déjà additionnés.

    @param sums: tableau (n_tirages, 4) ou (4,), dans l'ordre de L{COUNTS}.
    @return: C{(rappel, précision)}. Une valeur de dénominateur nul vaut NaN.
    """
    tp, fp, found, n_gt = (sums[..., i] for i in range(4))
    with np.errstate(divide="ignore", invalid="ignore"):
        return found / n_gt, tp / (tp + fp)


def _metrics_per_draw(counts: np.ndarray, draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rappel et précision d'un modèle pour chaque tirage de sites.

    @param counts: comptes par site, tableau (n_sites, 4) de L{_counts_by_site}.
    @param draws: tableau (n_tirages, n_sites) : chaque ligne est un tirage et contient les
        numéros des sites tirés. Un site tiré deux fois compte deux fois.
    @return: C{(rappel, précision)}, une valeur par tirage.
    """
    drawn_counts = counts[draws]           # (n_tirages, n_sites, 4) : les comptes des sites tirés
    return _recall_precision(drawn_counts.sum(axis=1))  # (n_tirages, 4) : le total de chaque tirage


def bootstrap_difference(predictions: pd.DataFrame, ground_truth: pd.DataFrame,
                         threshold: float | dict[str, float], cls: str | None = None,
                         n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED) -> pd.DataFrame:
    """Rappel et précision de chaque modèle et de la différence, avec intervalle à 95 %.

    L'intervalle est celui des percentiles de la différence sur les tirages. S'il ne contient
    pas 0, la différence n'est pas expliquée par le seul choix des sites.

    @param predictions: table des prédictions appariées.
    @param ground_truth: table de vérité terrain appariée.
    @param threshold: seuil commun ou dict source -> seuil.
    @param cls: restreint à une classe (ex. "vehicle-launcher") ; None = toutes les classes.
    @param n_bootstrap: nombre de tirages.
    @param seed: graine du générateur aléatoire.
    @return: une ligne par métrique (C{recall}, C{precision}) avec les colonnes :

        - C{baseline}, C{candidate}, C{delta} : valeurs observées sur le jeu complet ;
        - C{delta_low}, C{delta_high} : bornes de l'intervalle, tirages non définis ignorés ;
        - C{p_delta_positive} : part des tirages où le candidate est meilleur, parmi ceux
          où la différence est définie (NaN si aucun ne l'est).
    """
    if cls is not None:
        predictions = predictions[predictions["class"] == cls]
        ground_truth = ground_truth[ground_truth["class"] == cls]

    # 1. Comptes de chaque modèle, un site par ligne. On garde les sites avec au moins un objet
    # OU une prédiction : un site sans objet de la classe peut quand même avoir des faux
    # positifs, qui doivent compter dans la précision.
    sites = np.sort(pd.concat([ground_truth["site_id"], predictions["site_id"]]).unique())
    baseline_counts = _counts_by_site(predictions, ground_truth, threshold, "baseline", sites)
    candidate_counts = _counts_by_site(predictions, ground_truth, threshold, "candidate", sites)

    # 2. Valeurs observées : tous les sites, une fois chacun
    baseline_observed = _recall_precision(baseline_counts.sum(axis=0))
    candidate_observed = _recall_precision(candidate_counts.sum(axis=0))

    # 3. Tirages : autant de sites que dans le jeu, avec remise. Les deux modèles utilisent les
    # MÊMES tirages, c'est ce qui rend la comparaison appariée.
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sites), size=(n_bootstrap, len(sites)))
    baseline_drawn = _metrics_per_draw(baseline_counts, draws)
    candidate_drawn = _metrics_per_draw(candidate_counts, draws)

    # 4. Intervalle : on retire les 2,5 % de différences les plus basses et les plus hautes
    rows = []
    for i, metric in enumerate(("recall", "precision")):
        deltas = candidate_drawn[i] - baseline_drawn[i]
        # NaN > 0 vaut False : sans ce filtre, un tirage non défini compterait contre le candidate
        defined = deltas[~np.isnan(deltas)]
        rows.append({
            "metric": metric,
            "baseline": baseline_observed[i],
            "candidate": candidate_observed[i],
            "delta": candidate_observed[i] - baseline_observed[i],
            "delta_low": np.nanpercentile(deltas, 100 * ALPHA / 2),
            "delta_high": np.nanpercentile(deltas, 100 * (1 - ALPHA / 2)),
            "p_delta_positive": float(np.mean(defined > 0)) if defined.size else np.nan,
        })
    return pd.DataFrame(rows)
