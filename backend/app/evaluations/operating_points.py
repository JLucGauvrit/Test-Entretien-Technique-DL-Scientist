"""Points de fonctionnement : à quel seuil comparer le candidate au baseline ?

Les scores de deux modèles ne sont pas calibrés entre eux : comparer les deux au même
seuil (0,5) mélange un vrai gain de détection et un simple décalage des scores. Or
chaque version livrée a SON seuil chez le client. On fixe donc le baseline à son seuil
de production et on cherche le seuil du candidate qui égalise un critère opérationnel :

    - C{same_fp} : même charge analyste (autant de fausses alertes que le baseline),
      on regarde alors le rappel gagné ou perdu ;
    - C{same_precision} : même précision, idem ;
    - C{same_recall} : même rappel, on regarde alors les fausses alertes économisées ;
    - C{same_threshold} : même seuil numérique (la comparaison du collègue), pour référence.

@var FINE_THRESHOLDS: grille de seuils de 0,01 à 0,99 par pas de 0,01.
@var ALL_CLASSES: valeur de la colonne C{class} pour les lignes toutes classes confondues.
@var CRITERIA: les critères ci-dessus, dans l'ordre d'affichage.
"""

import numpy as np
import pandas as pd

from .metrics import metrics_by_threshold

FINE_THRESHOLDS = tuple(np.round(np.arange(0.01, 1.0, 0.01), 2))
ALL_CLASSES = "all"
CRITERIA = ("same_threshold", "same_fp", "same_precision", "same_recall")


def threshold_curves(predictions: pd.DataFrame, ground_truth: pd.DataFrame,
                     thresholds=FINE_THRESHOLDS) -> pd.DataFrame:
    """Métriques par seuil, par source et par classe, plus une classe "all" (toutes classes).

    @param predictions: table des prédictions appariées.
    @param ground_truth: table de vérité terrain appariée.
    @param thresholds: grille de seuils de confiance.
    @return: table de L{evaluations.metrics.metrics_by_threshold}, lignes "all" en premier.
    """
    by_class = metrics_by_threshold(predictions, ground_truth, thresholds, by=("source", "class"))
    overall = metrics_by_threshold(predictions, ground_truth, thresholds, by=("source",))
    overall.insert(1, "class", ALL_CLASSES)
    return pd.concat([overall, by_class], ignore_index=True)


def _nearest(index: pd.Index, value: float) -> float:
    """Valeur de la grille la plus proche d'une valeur donnée.

    @param index: grille de seuils.
    @param value: valeur cherchée.
    @return: le seuil de C{index} le plus proche de C{value}.
    """
    return float(index[np.abs(np.asarray(index) - value).argmin()])


def equivalent_thresholds(curves: pd.DataFrame, reference_threshold: float,
                          reference: str = "baseline", other: str = "candidate") -> pd.DataFrame:
    """Pour chaque classe et chaque critère, seuil de C{other} qui égale C{reference}.

    Le critère est une contrainte à respecter (« pas plus de FP », « au moins autant de
    rappel »...). Parmi les seuils qui la respectent, on garde le plus favorable : le plus bas
    pour C{same_fp} et C{same_precision} (rappel maximal), le plus haut pour C{same_recall}
    (fausses alertes minimales).

    @param curves: résultat de L{threshold_curves}. Les seuils sont pris sur sa grille.
    @param reference_threshold: seuil du modèle de référence, arrondi au plus proche sur la grille.
    @param reference: modèle dont le seuil est fixé.
    @param other: modèle dont on cherche le seuil.
    @return: une ligne par classe et par critère, avec C{reference_threshold}, C{threshold}, et
        pour C{recall}, C{precision}, C{tp} et C{fp} la valeur de C{other} et celle de la
        référence (suffixe C{_reference}). C{threshold} vaut NaN si aucun seuil de la grille ne
        satisfait le critère (ex. le candidate n'atteint jamais le rappel du baseline).
    """
    rows = []
    for cls, table in curves.groupby("class", sort=False):
        ref_curve = table[table["source"] == reference].set_index("threshold").sort_index()
        oth = table[table["source"] == other].set_index("threshold").sort_index()
        if ref_curve.empty or oth.empty:
            continue
        ref = ref_curve.loc[_nearest(ref_curve.index, reference_threshold)]

        def lowest(mask):   # plus bas seuil qui respecte la contrainte = rappel maximal
            return float(oth.index[mask][0]) if mask.any() else np.nan

        def highest(mask):  # plus haut seuil qui respecte la contrainte = FP minimal
            return float(oth.index[mask][-1]) if mask.any() else np.nan

        found = {
            "same_threshold": _nearest(oth.index, reference_threshold),
            "same_fp": lowest(oth["fp"] <= ref["fp"]),
            "same_precision": lowest(oth["precision"] >= ref["precision"]),
            "same_recall": highest(oth["recall"] >= ref["recall"]),
        }
        for criterion in CRITERIA:
            threshold = found[criterion]
            row = {"class": cls, "criterion": criterion,
                   "reference_threshold": float(ref.name), "threshold": threshold}
            for metric in ("recall", "precision", "tp", "fp"):
                row[f"{metric}_reference"] = ref[metric]
                row[metric] = oth.loc[threshold, metric] if not np.isnan(threshold) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def score_histograms(predictions: pd.DataFrame, bin_width: float = 0.02) -> pd.DataFrame:
    """Histogramme des scores par source, classe et statut (TP / FP), toutes les prédictions.

    Montre où chaque modèle place ses vrais et faux positifs : un décalage global des
    scores entre deux modèles explique qu'un même seuil n'ait pas le même effet.

    @param predictions: table des prédictions appariées, sans filtre sur le score.
    @param bin_width: largeur d'un intervalle de score.
    @return: colonnes C{source}, C{class}, C{status}, C{bin_start} (borne basse de l'intervalle)
        et C{count}. Les intervalles vides ne sont pas présents.
    """
    edges = np.round(np.arange(0.0, 1.0 + bin_width, bin_width), 4)
    table = predictions.assign(
        status=np.where(predictions["is_tp"], "TP", "FP"),
        bin_start=edges[np.clip(np.digitize(predictions["score"], edges) - 1, 0, len(edges) - 2)])
    return (table.groupby(["source", "class", "status", "bin_start"]).size()
            .rename("count").reset_index())
