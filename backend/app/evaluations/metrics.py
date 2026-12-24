"""Métriques de détection à partir des tables produites par L{evaluations.matching.match_dataset}.

    - Rappel : un objet de vérité terrain est « trouvé » au seuil t si la prédiction qui lui
      est appariée a un score >= t (colonne C{matched_score}).
    - Précision : parmi les prédictions de score >= t, part de celles qui sont des TP
      (colonne C{is_tp}).
    - F1 : un seul chiffre pour les deux, 2 x P x R / (P + R). Il dépend du seuil choisi et
      donne le même poids au rappel et à la précision.

Comme l'appariement est fait du score le plus haut au plus bas, ces deux calculs sont
exactement ceux qu'on obtiendrait en réappariant seulement les prédictions >= t. On peut
donc tester tous les seuils sans refaire l'appariement.

@var DEFAULT_BY: regroupement par défaut, par modèle et par classe.
@var DEFAULT_THRESHOLDS: seuils de confiance de 0,05 à 0,95 par pas de 0,05.
"""

import numpy as np
import pandas as pd

DEFAULT_BY = ("source", "class")
DEFAULT_THRESHOLDS = tuple(np.round(np.arange(0.05, 1.0, 0.05), 2))


def _per_row_threshold(table: pd.DataFrame, threshold: float | dict[str, float]):
    """Donne le seuil à appliquer à chaque ligne d'une table.

    @param table: table avec une colonne C{source}.
    @param threshold: seuil unique, ou un seuil par modèle, par exemple
        C{{"baseline": 0.5, "candidate": 0.7}}.
    @return: le seuil unique tel quel, ou une Series alignée sur C{table}.
    """
    if isinstance(threshold, dict):
        return table["source"].map(threshold).astype(float)
    return threshold


def metrics_at_threshold(predictions: pd.DataFrame, ground_truth: pd.DataFrame,
                         threshold: float | dict[str, float], by=DEFAULT_BY) -> pd.DataFrame:
    """TP, FP, FN, rappel, précision et F1 à un seuil de confiance, pour chaque groupe de C{by}.

    @param predictions: table des prédictions appariées.
    @param ground_truth: table de vérité terrain appariée (une ligne par objet et par modèle).
    @param threshold: un seuil commun, ou un dict source -> seuil. Chaque version livrée a son
        propre seuil chez le client, donc on doit pouvoir comparer les modèles à des seuils
        différents (ex. à charge analyste égale).
    @param by: colonnes de regroupement, communes aux deux tables : source, class, site_id,
        provider, satellite, snow_cover_pct...
    @return: une ligne par groupe avec C{n_gt} (objets réels), C{found} (objets trouvés), C{tp},
        C{fp}, C{fn}, C{recall}, C{precision} et C{f1}. Une métrique dont le dénominateur est nul
        (aucun objet, ou aucune prédiction gardée) vaut NaN, pas 0. Le F1 vaut
        0 dans ces deux cas, car il n'y a aucun TP.
    """
    by = list(by)
    kept = predictions[predictions["score"] >= _per_row_threshold(predictions, threshold)]

    n_gt = ground_truth.groupby(by).size()
    found = ground_truth[ground_truth["matched_score"]
                         >= _per_row_threshold(ground_truth, threshold)].groupby(by).size()
    tp = kept[kept["is_tp"]].groupby(by).size()
    fp = kept[~kept["is_tp"]].groupby(by).size()

    out = pd.concat({"n_gt": n_gt, "found": found, "tp": tp, "fp": fp}, axis=1)
    out = out.fillna(0).astype(int)
    out["fn"] = out["n_gt"] - out["found"]
    # groupe sans objet de vérité terrain ou sans prédiction : métrique non définie (NaN)
    out["recall"] = (out["found"] / out["n_gt"]).where(out["n_gt"] > 0)
    out["precision"] = (out["tp"] / (out["tp"] + out["fp"])).where(out["tp"] + out["fp"] > 0)
    # 2TP / (2TP + FP + FN) = 2PR / (P + R), mais reste défini quand P ou R ne l'est pas
    out["f1"] = 2 * out["tp"] / (2 * out["tp"] + out["fp"] + out["fn"])
    return out.reset_index()


def metrics_by_threshold(predictions: pd.DataFrame, ground_truth: pd.DataFrame,
                         thresholds=DEFAULT_THRESHOLDS, by=DEFAULT_BY) -> pd.DataFrame:
    """Mêmes métriques pour une série de seuils (courbes rappel / précision).

    @param predictions: table des prédictions appariées.
    @param ground_truth: table de vérité terrain appariée.
    @param thresholds: seuils de confiance à évaluer, communs aux deux modèles.
    @param by: colonnes de regroupement, voir L{metrics_at_threshold}.
    @return: les tables de L{metrics_at_threshold} mises bout à bout, avec une colonne
        C{threshold} en plus.
    """
    tables = [metrics_at_threshold(predictions, ground_truth, t, by).assign(threshold=t)
              for t in thresholds]
    return pd.concat(tables, ignore_index=True)


def compare_models(table: pd.DataFrame, keys=("class", "threshold")) -> pd.DataFrame:
    """Met baseline et candidate côte à côte et calcule la différence candidate - baseline.

    @param table: résultat de L{metrics_at_threshold} ou L{metrics_by_threshold}, avec la
        colonne C{source}.
    @param keys: colonnes qui identifient une ligne de comparaison.
    @return: une ligne par combinaison de C{keys}, avec les colonnes C{_baseline}, C{_candidate}
        et C{_delta} pour le rappel et la précision. Un delta positif est en faveur du candidate.
    """
    keys = list(keys)
    wide = table.pivot_table(index=keys, columns="source", values=["recall", "precision"])
    out = pd.DataFrame(index=wide.index)
    for metric in ("recall", "precision"):
        out[f"{metric}_baseline"] = wide[(metric, "baseline")]
        out[f"{metric}_candidate"] = wide[(metric, "candidate")]
        out[f"{metric}_delta"] = out[f"{metric}_candidate"] - out[f"{metric}_baseline"]
    return out.reset_index()
