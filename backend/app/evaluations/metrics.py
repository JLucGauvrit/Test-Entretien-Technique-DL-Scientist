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
    @raise ValueError: dict auquel il manque un modèle présent dans la table.
    """
    if isinstance(threshold, dict):
        # Sans ce contrôle, le seuil manquant serait NaN et le modèle aurait un rappel de 0
        missing = set(table["source"]) - set(threshold)
        if missing:
            raise ValueError(f"Seuil de confiance manquant pour : {sorted(missing)}")
        return table["source"].map(threshold).astype(float)
    return threshold


def recall(found: pd.Series, n_gt: pd.Series) -> pd.Series:
    """Rappel : quelle part des véhicules réels est trouvée ?

    @param found: nombre d'objets trouvés, une valeur par groupe.
    @param n_gt: nombre d'objets réels, une valeur par groupe.
    @return: C{found / n_gt} ; NaN si le groupe n'a aucun objet, car il n'y avait rien à trouver.
    """
    return (found / n_gt).where(n_gt > 0)


def precision(tp: pd.Series, fp: pd.Series) -> pd.Series:
    """Précision : quelle part des alertes est correcte ?

    @param tp: nombre d'alertes correctes, une valeur par groupe.
    @param fp: nombre de fausses alertes, une valeur par groupe.
    @return: C{tp / (tp + fp)} ; NaN si le groupe n'a aucune alerte, car il n'y a rien à juger.
    """
    n_alerts = tp + fp
    return (tp / n_alerts).where(n_alerts > 0)


def f1_score(tp: pd.Series, fp: pd.Series, fn: pd.Series) -> pd.Series:
    """F1 : bilan du rappel et de la précision, avec le même poids pour les deux.

    Égal à 2PR / (P + R), mais calculé à partir des comptes : il reste défini quand P ou R ne
    l'est pas.

    @param tp: nombre d'alertes correctes, une valeur par groupe.
    @param fp: nombre de fausses alertes, une valeur par groupe.
    @param fn: nombre d'objets manqués, une valeur par groupe.
    @return: C{2TP / (2TP + FP + FN)} ; 0 sans aucun TP, NaN si le groupe n'a ni objet ni alerte.
    """
    return 2 * tp / (2 * tp + fp + fn)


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

    # 1. Ce qui passe le seuil. Un objet jamais détecté a un matched_score NaN, et NaN >= seuil
    # est toujours faux : il n'est donc jamais compté comme trouvé.
    kept = predictions[predictions["score"] >= _per_row_threshold(predictions, threshold)]
    found_objects = ground_truth[
        ground_truth["matched_score"] >= _per_row_threshold(ground_truth, threshold)]

    # 2. Nombre de lignes par groupe. Un groupe absent d'une des tables y compte pour 0.
    rows_to_count = {"n_gt": ground_truth, "found": found_objects,
                     "tp": kept[kept["is_tp"]], "fp": kept[~kept["is_tp"]]}
    counts = {name: rows.groupby(by).size() for name, rows in rows_to_count.items()}
    out = pd.concat(counts, axis=1).fillna(0).astype(int)
    out["fn"] = out["n_gt"] - out["found"]

    # 3. Métriques de chaque groupe
    out["recall"] = recall(out["found"], out["n_gt"])
    out["precision"] = precision(out["tp"], out["fp"])
    out["f1"] = f1_score(out["tp"], out["fp"], out["fn"])
    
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
