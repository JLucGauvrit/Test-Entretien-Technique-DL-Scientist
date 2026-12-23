"""Tests de evaluations.matrice_confusion sur une image calculable à la main."""

import pandas as pd
from shapely.geometry import box

from evaluations.matrice_confusion import confusion_matrix

L, A, M = "vehicle-launcher", "vehicle-armored", "vehicle-military"


def test_confusion_matrix():
    """Un cas de chaque : bien classé, mal classé, sous le seuil, fausse alerte sans objet."""
    image = {"source": "candidate", "provider": "PLANET", "acquisition_id": "A1"}
    ground_truth = pd.DataFrame([
        {**image, "class": A, "matched_score": 0.9, "geometry": box(0, 0, 4, 4)},    # trouvé
        {**image, "class": L, "matched_score": None, "geometry": box(20, 0, 24, 4)},  # mal classé
        {**image, "class": L, "matched_score": 0.3, "geometry": box(40, 0, 44, 4)},   # sous le seuil
    ])
    predictions = pd.DataFrame([
        {**image, "class": A, "score": 0.9, "is_tp": True, "geometry": box(0, 0, 4, 4)},
        {**image, "class": M, "score": 0.8, "is_tp": False, "geometry": box(20, 0, 24, 4)},
        {**image, "class": L, "score": 0.3, "is_tp": True, "geometry": box(40, 0, 44, 4)},
        {**image, "class": M, "score": 0.7, "is_tp": False, "geometry": box(60, 0, 64, 4)},  # rien ici
    ])

    table = confusion_matrix(predictions, ground_truth, {"candidate": 0.5}, iou_threshold=0.5)

    counts = dict(zip(zip(table["true_class"], table["predicted_class"]), table["count"]))
    assert counts == {(A, A): 1, (L, M): 1, (L, "background"): 1, ("background", M): 1}


def test_misclassified_vehicle_needs_enough_overlap():
    """Sous le seuil d'IoU, la mauvaise classe n'est pas une confusion : un manqué et une fausse alerte."""
    image = {"source": "candidate", "provider": "PLANET", "acquisition_id": "A1"}
    ground_truth = pd.DataFrame([
        {**image, "class": L, "matched_score": float("nan"), "geometry": box(0, 0, 4, 4)}])
    predictions = pd.DataFrame([
        {**image, "class": M, "score": 0.8, "is_tp": False, "geometry": box(2, 0, 6, 4)}])  # IoU 1/3

    def counts(iou_threshold):
        """Nombre d'objets par case (vraie classe, classe prédite)."""
        table = confusion_matrix(predictions, ground_truth, {"candidate": 0.5}, iou_threshold)
        return dict(zip(zip(table["true_class"], table["predicted_class"]), table["count"]))

    assert counts(0.5) == {(L, "background"): 1, ("background", M): 1}
    assert counts(0.3) == {(L, M): 1}
