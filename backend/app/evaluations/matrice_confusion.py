"""Matrice de confusion : quelle classe le modèle donne-t-il à chaque véhicule réel ?

On repart de l'appariement par classe de L{evaluations.matching} : les TP forment la
diagonale. Les objets manqués et les fausses alertes sont ensuite appariés entre eux sans
regarder la classe : chaque paire est une confusion. Le reste va dans le « fond ».

Les totaux restent donc ceux de L{evaluations.metrics}, pour chaque classe : diagonale = TP,
reste de la ligne = FN, reste de la colonne = FP.

@var BACKGROUND: nom de la classe « fond » (rien à cet endroit).
"""

import pandas as pd

from .matching import best_free_object

BACKGROUND = "background"


def match_leftovers(false_alarms: pd.DataFrame, missed: pd.DataFrame,
                    iou_threshold: float) -> list[tuple[str, str]]:
    """Apparie les fausses alertes et les objets manqués d'UNE image, pour UN modèle.

    Même règle gloutonne que L{evaluations.matching.match_group}, mais toutes classes
    confondues : chaque fausse alerte, de la plus sûre à la moins sûre, prend l'objet encore
    libre avec lequel son IoU est la plus grande.

    @param false_alarms: prédictions gardées mais non appariées (colonnes C{class}, C{score} et
        C{geometry} en mètres).
    @param missed: objets réels non trouvés (colonnes C{class} et C{geometry} en mètres).
    @param iou_threshold: IoU minimale pour accepter une paire.
    @return: une liste de paires C{(vraie classe, classe prédite)}. L{BACKGROUND} remplace la
        vraie classe d'une fausse alerte sans objet en face, et la classe prédite d'un objet
        sans détection en face.
    """
    false_alarms = false_alarms.sort_values("score", ascending=False)
    object_classes = list(missed["class"])
    object_geometries = list(missed["geometry"])
    taken = set()  # positions des objets déjà appariés
    pairs = []

    # 1. Chaque fausse alerte : un véhicule manqué au même endroit, ou rien ?
    for predicted_class, geometry in zip(false_alarms["class"], false_alarms["geometry"]):
        best_object, best_iou = best_free_object(geometry, object_geometries, taken)
        if best_object is not None and best_iou >= iou_threshold:
            taken.add(best_object)
            pairs.append((object_classes[best_object], predicted_class))  # bien localisé, mal classé
        else:
            pairs.append((BACKGROUND, predicted_class))

    # 2. Les objets encore libres n'ont aucune détection en face
    for i, true_class in enumerate(object_classes):
        if i not in taken:
            pairs.append((true_class, BACKGROUND))
    return pairs


def confusion_matrix(predictions: pd.DataFrame, ground_truth: pd.DataFrame,
                     thresholds: dict[str, float], iou_threshold: float) -> pd.DataFrame:
    """Compte les paires (vraie classe, classe prédite), par modèle et par fournisseur.

    Si deux détections couvrent le même véhicule, celle de la bonne classe est prioritaire
    (c'est déjà un TP) ; l'autre est comptée comme une fausse alerte.

    @param predictions: prédictions appariées par L{evaluations.matching.match_dataset}.
    @param ground_truth: vérité terrain appariée par la même fonction.
    @param thresholds: seuil de confiance de chaque modèle, C{{"baseline": t_b, "candidate": t_c}}.
    @param iou_threshold: seuil d'IoU, le même que celui de l'appariement.
    @return: une ligne par case non nulle, avec C{source}, C{provider}, C{true_class},
        C{predicted_class} et C{count}. Une case absente vaut 0.
    """
    rows = []
    for source, threshold in thresholds.items():
        kept = predictions[(predictions["source"] == source) & (predictions["score"] >= threshold)]
        objects = ground_truth[ground_truth["source"] == source]
        is_found = objects["matched_score"] >= threshold

        # 1. Diagonale : les objets trouvés avec la bonne classe
        found = objects[is_found]
        for provider, cls in zip(found["provider"], found["class"]):
            rows.append((source, provider, cls, cls))

        # 2. Le reste, image par image : confusions ou fond
        false_alarms = kept[~kept["is_tp"]]
        missed = objects[~is_found]
        images = pd.concat([false_alarms, missed])[["acquisition_id", "provider"]].drop_duplicates()
        for acquisition_id, provider in zip(images["acquisition_id"], images["provider"]):
            image_false_alarms = false_alarms[false_alarms["acquisition_id"] == acquisition_id]
            image_missed = missed[missed["acquisition_id"] == acquisition_id]
            for true_class, predicted_class in match_leftovers(image_false_alarms, image_missed,
                                                               iou_threshold):
                rows.append((source, provider, true_class, predicted_class))

    # 3. Nombre de lignes par case de la matrice
    columns = ["source", "provider", "true_class", "predicted_class"]
    return pd.DataFrame(rows, columns=columns).value_counts(sort=False).reset_index(name="count")
