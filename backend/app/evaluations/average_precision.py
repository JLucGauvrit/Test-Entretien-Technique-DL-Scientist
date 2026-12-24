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

    Exemple avec 3 objets et des prédictions TP, FP, TP, FP de la plus sûre à la moins sûre::

        rappel                 1/3   1/3   2/3   2/3
        précision              1     1/2   2/3   1/2
        précision décroissante 1     2/3   2/3   1/2
        AP = 1/3 x 1 + 1/3 x 2/3 = 0,56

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

    # 1. On descend la liste du score le plus haut au plus bas. À chaque ligne : combien de
    # prédictions gardées jusqu'ici, et combien de TP parmi elles ?
    order = np.argsort(-scores, kind="stable")
    scores, is_tp = scores[order], is_tp[order]
    n_kept = np.arange(1, len(scores) + 1)
    n_tp = np.cumsum(is_tp)

    # 2. Un point (rappel, précision) par score distinct : aucun seuil ne sépare deux scores
    # égaux, donc on ne lit les comptes qu'à la dernière ligne de chaque score
    is_last_of_score = np.append(scores[1:] != scores[:-1], True)
    recall = n_tp[is_last_of_score] / n_gt
    precision = n_tp[is_last_of_score] / n_kept[is_last_of_score]

    # 3. Précision décroissante : la meilleure précision à ce rappel ou au-delà. Le maximum
    # cumulé se calcule en partant de la fin, d'où les deux inversions [::-1].
    best_precision = np.maximum.accumulate(precision[::-1])[::-1]

    # 4. Aire sous la courbe : largeur de chaque marche (rappel gagné) x hauteur (précision)
    recall_gained = np.diff(recall, prepend=0.0)
    return float(np.sum(recall_gained * best_precision))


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

        # 1. Une AP par classe
        class_rows = []
        for cls in classes:
            class_predictions = source_predictions[source_predictions["class"] == cls]
            n_gt = int((source_objects["class"] == cls).sum())
            ap = average_precision(class_predictions["score"], class_predictions["is_tp"], n_gt)
            class_rows.append({"source": source, "class": cls, "n_gt": n_gt, "ap": ap})

        # 2. Le mAP : moyenne simple des AP (pandas ignore les NaN), placé avant les classes
        mean_ap = pd.Series([row["ap"] for row in class_rows], dtype=float).mean()
        rows.append({"source": source, "class": MEAN_AP, "n_gt": len(source_objects), "ap": mean_ap})
        rows += class_rows
    return pd.DataFrame(rows, columns=["source", "class", "n_gt", "ap"])
