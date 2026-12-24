"""Appariement des prédictions avec la vérité terrain.

Pour savoir si une prédiction est correcte, on cherche l'objet réel qu'elle recouvre.
Le recouvrement est mesuré par l'IoU (intersection sur union), calculée en mètres.

Règles d'appariement :

    - une prédiction ne peut être appariée qu'à un objet de la même acquisition et de la
      même classe : un véhicule bien localisé mais mal classé compte comme un FP pour la
      classe prédite et un FN pour la vraie classe ;
    - chaque objet est apparié au plus une fois : une deuxième détection du même véhicule
      est un FP ;
    - les prédictions sont traitées du score le plus haut au plus bas (appariement glouton).

L'appariement est fait une seule fois, sans seuil de confiance : le seuil est appliqué
ensuite, dans L{evaluations.metrics}.

@var IOU_THRESHOLD: IoU minimale par défaut pour accepter un appariement.
@var M_PER_DEG_LAT: mètres par degré de latitude.
@var M_PER_DEG_LON: mètres par degré de longitude à l'équateur (à multiplier par le cosinus
    de la latitude ailleurs).
"""

import math

import pandas as pd
from shapely import make_valid
from shapely.ops import transform
from shapely.geometry import Polygon

from .data_collect import Dataset



IOU_THRESHOLD = 0.5          # seuil d'IoU par défaut
M_PER_DEG_LAT = 110_540      # mètres par degré de latitude
M_PER_DEG_LON = 111_320      # mètres par degré de longitude à l'équateur

def to_meters(polygon: Polygon, lon0: float, lat0: float) -> Polygon:
    """Projette un polygone lon/lat en mètres, autour du centre (lon0, lat0).

    Les mètres rendent les surfaces lisibles et l'affichage fidèle. L'IoU, elle, serait la même
    en degrés : la projection multiplie toutes les surfaces d'une image par le même facteur,
    qui disparaît dans le rapport. L'approximation locale (plan tangent) suffit à l'échelle
    d'un site.

    @param polygon: polygone en degrés (WGS84, ordre lon/lat).
    @param lon0: longitude du centre de l'acquisition, en degrés.
    @param lat0: latitude du centre de l'acquisition, en degrés.
    @return: géométrie en mètres, origine au centre. Un polygone invalide est réparé, ce qui
        peut donner un MultiPolygon.
    """
    # Les méridiens se resserrent vers les pôles : un degré de longitude y est plus court
    m_per_deg_lon = M_PER_DEG_LON * math.cos(math.radians(lat0))

    def offset_from_center(lon, lat):
        """Convertit des coordonnées en degrés en décalages (est, nord) en mètres.

        Formule::

            delta x = (lon - lon0) * M_PER_DEG_LON * cos(lat0)
            delta y = (lat - lat0) * M_PER_DEG_LAT
        """
        return (lon - lon0) * m_per_deg_lon, (lat - lat0) * M_PER_DEG_LAT

    return make_valid(transform(offset_from_center, polygon))


def iou(a: Polygon, b: Polygon) -> float:
    """Intersection sur union de deux polygones.

    @param a: premier polygone, en mètres.
    @param b: second polygone, dans le même repère.
    @return: valeur entre 0 (disjoints) et 1 (identiques) ; 0 si les deux polygones sont vides.
    """
    intersection = a.intersection(b).area
    union = a.union(b).area

    if union == 0:  # deux polygones vides : on évite la division par zéro
        return 0.0
    return intersection / union


def best_free_object(geometry: Polygon, object_geometries: list[Polygon],
                     taken: set[int]) -> tuple[int | None, float]:
    """Cherche l'objet encore libre que la prédiction recouvre le mieux.

    Sert à L{match_group} et à la matrice de confusion (L{evaluations.matrice_confusion}).

    @param geometry: polygone de la prédiction, en mètres.
    @param object_geometries: polygones de tous les objets possibles, en mètres.
    @param taken: positions des objets déjà appariés, à ignorer.
    @return: C{(position de l'objet, IoU)} ; C{(None, 0.0)} si aucun objet libre n'est recouvert.
    """
    best_object, best_iou = None, 0.0
    for i, object_geometry in enumerate(object_geometries):
        if i in taken:
            continue
        overlap = iou(geometry, object_geometry)
        if overlap > best_iou:
            best_object, best_iou = i, overlap
    return best_object, best_iou


def match_group(predictions: pd.DataFrame, ground_truth: pd.DataFrame, iou_threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Appariement glouton pour UNE acquisition, UNE source, UNE classe.

    Chaque prédiction, de la plus sûre à la moins sûre, prend l'objet encore libre avec lequel
    son IoU est la plus grande, à condition d'atteindre C{iou_threshold}.

    @param predictions: prédictions du groupe (colonnes C{score} et C{geometry} en mètres).
    @param ground_truth: objets réels du groupe (colonne C{geometry} en mètres).
    @param iou_threshold: IoU minimale pour accepter l'appariement.
    @return: deux tables :

        - les prédictions triées par score décroissant, avec C{is_tp} (True si appariée) et
          C{iou}, la meilleure IoU parmi les objets encore LIBRES : une deuxième détection du
          même véhicule peut donc avoir une IoU de 0 ;
        - la vérité terrain avec C{matched_score}, score de la prédiction appariée (NaN si
          l'objet n'est jamais détecté).
    """
    # 1. Les prédictions les plus sûres choisissent en premier
    predictions = predictions.sort_values("score", ascending=False)
    object_geometries = list(ground_truth["geometry"])

    taken = set()                                            # positions des objets déjà appariés
    matched_scores = [float("nan")] * len(object_geometries)  # une valeur par objet
    best_ious, is_tp = [], []                                # une valeur par prédiction

    # 2. Chaque prédiction prend le meilleur objet encore libre, si l'IoU suffit
    for score, geometry in zip(predictions["score"], predictions["geometry"]):
        best_object, best_iou = best_free_object(geometry, object_geometries, taken)
        is_matched = best_object is not None and best_iou >= iou_threshold
        
        if is_matched:
            taken.add(best_object)
            matched_scores[best_object] = score
        best_ious.append(best_iou)
        is_tp.append(is_matched)

    # 3. Ajout des résultats en colonnes. Types imposés : sinon une liste vide (groupe sans
    # prédiction) donne une colonne non booléenne, la concaténation passe is_tp en object et
    # `~is_tp` ne nie plus rien.
    predictions = predictions.assign(iou=pd.Series(best_ious, index=predictions.index, dtype=float),
                                     is_tp=pd.Series(is_tp, index=predictions.index, dtype=bool))
    ground_truth = ground_truth.assign(
        matched_score=pd.Series(matched_scores, index=ground_truth.index, dtype=float))

    return predictions, ground_truth


def _select_group(table: pd.DataFrame, acquisition_id: str, cls: str) -> pd.DataFrame:
    """Garde les lignes d'UNE image et d'UNE classe.

    @param table: détections avec les colonnes C{acquisition_id} et C{class}.
    @param acquisition_id: image voulue.
    @param cls: classe voulue.
    @return: les lignes correspondantes, table vide s'il n'y en a aucune.
    """
    return table[(table["acquisition_id"] == acquisition_id) & (table["class"] == cls)]


def match_dataset(dataset: Dataset,
                  iou_threshold: float = IOU_THRESHOLD) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apparie tout le jeu de données, pour le baseline puis pour le candidate.

    C'est l'étape lente de l'évaluation.

    @param dataset: jeu chargé par L{evaluations.data_collect.load_dataset}.
    @param iou_threshold: IoU minimale pour accepter un appariement.
    @return: C{(table_predictions, table_verite_terrain)}, au format de L{match_group} avec les
        métadonnées d'acquisition en plus. Chaque objet réel apparaît DEUX fois dans la
        seconde table, une par modèle, car il peut être trouvé par l'un et manqué par l'autre :
        la colonne C{source} y vaut le modèle évalué, et non C{ground_truth}.
    """
    # 1. Toutes les géométries en mètres, autour du centre de leur image
    detections = dataset.detections_with_metadata()
    detections["geometry"] = [
        to_meters(geometry, lon0, lat0) for geometry, lon0, lat0
        in zip(detections["geometry"], detections["center_lon"], detections["center_lat"])]
    objects = detections[detections["source"] == "ground_truth"]

    matched_predictions, matched_objects = [], []
    for model in ("baseline", "candidate"):
        predictions = detections[detections["source"] == model]

        # 2. Groupes (image, classe) avec au moins un objet OU une prédiction : un groupe sans
        # prédiction donne des objets manqués, un groupe sans objet donne des fausses alertes
        object_groups = set(zip(objects["acquisition_id"], objects["class"]))
        prediction_groups = set(zip(predictions["acquisition_id"], predictions["class"]))

        # 3. Appariement de chaque groupe, indépendamment des autres
        for acquisition_id, cls in sorted(object_groups | prediction_groups):
            group_predictions, group_objects = match_group(
                _select_group(predictions, acquisition_id, cls),
                _select_group(objects, acquisition_id, cls), iou_threshold)
            matched_predictions.append(group_predictions)
            matched_objects.append(group_objects.assign(source=model))

    return (pd.concat(matched_predictions, ignore_index=True),
            pd.concat(matched_objects, ignore_index=True))
