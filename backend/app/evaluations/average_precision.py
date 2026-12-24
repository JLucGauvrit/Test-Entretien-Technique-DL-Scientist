"""AP par classe et mAP : qualité d'un modèle sans choisir de seuil de confiance.

Pour une classe, on descend la liste des prédictions du score le plus haut au plus bas et on
recalcule la précision et le rappel à chaque étape. L'AP (Average Precision) est l'aire sous
la courbe précision-rappel obtenue. Le mAP est la moyenne simple des AP des classes : chaque
classe pèse autant, quel que soit son nombre d'objets.

L'AP dépend seulement de l'ordre des scores, pas de leur valeur : si un modèle augmente tous
ses scores sans changer leur ordre, son AP ne bouge pas. C'est ce qui la rend utile pour
comparer deux modèles dont les scores ne sont pas à la même échelle.

@var MEAN_AP: valeur de la colonne C{class} pour la ligne du mAP.
"""

import numpy as np
import pandas as pd

MEAN_AP = "all"


def average_precision(scores, is_tp, n_gt: int) -> float:
    """Aire sous la courbe précision-rappel d'UNE classe, pour UN modèle.

    La précision est d'abord rendue décroissante : à chaque rappel, on prend la meilleure
    précision atteinte à ce rappel ou au-delà. C'est la convention VOC (depuis 2010), sans
    échantillonnage ; COCO utilise la même courbe mais la lit en 101 points.

    @param scores: score de chaque prédiction, dans n'importe quel ordre.
    @param is_tp: True si la prédiction est appariée à un objet, dans le même ordre.
    @param n_gt: nombre d'objets réels de la classe.
    @return: valeur entre 0 et 1 ; NaN si la classe n'a aucun objet (rappel non défini), 0 si
        elle a des objets mais aucune prédiction.
    """
    if n_gt == 0:
        return float("nan")
    scores, is_tp = np.asarray(scores, dtype=float), np.asarray(is_tp, dtype=bool)
    if len(scores) == 0:
        return 0.0

    # 1. Du score le plus haut au plus bas, TP cumulés et nombre de prédictions gardées
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    tp = np.cumsum(is_tp[order])
    kept = np.arange(1, len(scores) + 1)

    # 2. Aucun seuil ne sépare deux scores égaux : on garde un seul point par score distinct
    last_of_score = np.append(scores[1:] != scores[:-1], True)
    recall = tp[last_of_score] / n_gt
    precision = tp[last_of_score] / kept[last_of_score]

    # 3. Précision décroissante : maximum en partant de la fin
    precision = np.maximum.accumulate(precision[::-1])[::-1]

    # 4. Aire : largeur de chaque marche (rappel gagné) x hauteur (précision)
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def average_precision_table(predictions: pd.DataFrame, ground_truth: pd.DataFrame) -> pd.DataFrame:
    """AP de chaque classe et mAP, pour chaque modèle.

    Toutes les prédictions sont utilisées, sans filtre sur le score. L'IoU est celle de
    l'appariement : à 0,5, on obtient l'AP50 et le mAP50.

    @param predictions: prédictions appariées par L{evaluations.matching.match_dataset}.
    @param ground_truth: vérité terrain appariée par la même fonction.
    @return: colonnes C{source}, C{class}, C{n_gt} et C{ap}. La ligne L{MEAN_AP} de chaque
        modèle contient le mAP ; les classes sans objet (AP NaN) n'y sont pas comptées.
    """
    classes = sorted(set(ground_truth["class"]) | set(predictions["class"]))
    rows = []
    for source in sorted(ground_truth["source"].unique()):
        source_predictions = predictions[predictions["source"] == source]
        source_objects = ground_truth[ground_truth["source"] == source]
        class_rows = []
        for cls in classes:
            p = source_predictions[source_predictions["class"] == cls]
            n_gt = int((source_objects["class"] == cls).sum())
            class_rows.append({"source": source, "class": cls, "n_gt": n_gt,
                               "ap": average_precision(p["score"], p["is_tp"], n_gt)})
        # pandas ignore les NaN dans la moyenne
        mean_ap = pd.Series([row["ap"] for row in class_rows], dtype=float).mean()
        rows.append({"source": source, "class": MEAN_AP, "n_gt": len(source_objects), "ap": mean_ap})
        rows += class_rows
    return pd.DataFrame(rows, columns=["source", "class", "n_gt", "ap"])
