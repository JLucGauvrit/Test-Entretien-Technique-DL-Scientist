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

    Un degré de longitude est plus court loin de l'équateur : sans projection, les surfaces
    seraient déformées. L'approximation locale (plan tangent) suffit à l'échelle d'un site.

    @param polygon: polygone en degrés (WGS84, ordre lon/lat).
    @param lon0: longitude du centre de l'acquisition, en degrés.
    @param lat0: latitude du centre de l'acquisition, en degrés.
    @return: géométrie en mètres, origine au centre. Un polygone invalide est réparé, ce qui
        peut donner un MultiPolygon.
    """

    def f(lon, lat):
        """Convertit des coordonnées en degrés en décalages (est, nord) en mètres."""
        return (lon - lon0) * m_per_deg_lon, (lat - lat0) * M_PER_DEG_LAT

    m_per_deg_lon = M_PER_DEG_LON * math.cos(math.radians(lat0))

    return make_valid(transform(f, polygon))


def iou(a: Polygon, b: Polygon) -> float:
    """Intersection sur union de deux polygones.

    @param a: premier polygone, en mètres.
    @param b: second polygone, dans le même repère.
    @return: valeur entre 0 (disjoints) et 1 (identiques) ; 0 si les deux polygones sont vides.
    """
    intersection = a.intersection(b).area
    union = a.union(b).area

    # pour éviter les divisions par zéro (cas où les polygones sont vides)
    if union == 0:
        return 0.0
    
    return intersection / union


def match_group(predictions: pd.DataFrame, ground_truth: pd.DataFrame,
                iou_threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Appariement glouton pour UNE acquisition, UNE source, UNE classe.

    Chaque prédiction, de la plus sûre à la moins sûre, prend l'objet encore libre avec lequel
    son IoU est la plus grande, à condition d'atteindre C{iou_threshold}.

    @param predictions: prédictions du groupe (colonnes C{score} et C{geometry} en mètres).
    @param ground_truth: objets réels du groupe (colonne C{geometry} en mètres).
    @param iou_threshold: IoU minimale pour accepter l'appariement.
    @return: deux tables :

        - les prédictions triées par score décroissant, avec C{iou} (meilleure IoU parmi les
          objets encore libres) et C{is_tp} (True si appariée) ;
        - la vérité terrain avec C{matched_score}, score de la prédiction appariée (NaN si
          l'objet n'est jamais détecté).
    """
    predictions = predictions.sort_values("score", ascending=False)
    ground_truth_geo = list(ground_truth["geometry"])
    taken = set()  # indices des objets déjà appariés

    ground_truth_scores = [float("nan")] * len(ground_truth_geo)
    iou_scores, is_tp = [], []

    for score, geom in zip(predictions["score"], predictions["geometry"]):
        best_iou, best_j = 0.0, None
        for j, gt_geom in enumerate(ground_truth_geo):
            if j in taken:
                continue
            value = iou(geom, gt_geom)
            if value > best_iou:
                best_iou, best_j = value, j

        matched = best_j is not None and best_iou >= iou_threshold
        if matched:
            taken.add(best_j)
            ground_truth_scores[best_j] = score
        iou_scores.append(best_iou)
        is_tp.append(matched)

    # Types imposés : sinon une liste vide (groupe sans prédiction) donne une colonne non
    # booléenne, la concaténation passe is_tp en object et `~is_tp` ne nie plus rien.
    predictions = predictions.assign(iou=pd.Series(iou_scores, index=predictions.index, dtype=float),
                                     is_tp=pd.Series(is_tp, index=predictions.index, dtype=bool))
    ground_truth = ground_truth.assign(
        matched_score=pd.Series(ground_truth_scores, index=ground_truth.index, dtype=float))

    return predictions, ground_truth


def match_dataset(dataset: Dataset,
                  iou_threshold: float = IOU_THRESHOLD) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apparie tout le jeu de données, pour le baseline puis pour le candidate.

    C'est l'étape lente de l'évaluation.

    @param dataset: jeu chargé par L{evaluations.data_collect.load_dataset}.
    @param iou_threshold: IoU minimale pour accepter un appariement.
    @return: C{(table_predictions, table_verite_terrain)}, au format de L{match_group} avec les
        métadonnées d'acquisition en plus. Chaque objet réel apparaît DEUX fois dans la
        seconde table, une par modèle : la colonne C{source} y vaut le modèle évalué, et non
        C{ground_truth}.
    """
    df = dataset.detections_with_metadata()
    df["geometry"] = [to_meters(g, lon, lat)
                      for g, lon, lat in zip(df["geometry"], df["center_lon"], df["center_lat"])]

    gt_all = df[df["source"] == "ground_truth"]
    pred_tables, gt_tables = [], []
    for source in ("baseline", "candidate"):
        preds_all = df[df["source"] == source]
        keys = set(zip(gt_all["acquisition_id"], gt_all["class"])) | \
               set(zip(preds_all["acquisition_id"], preds_all["class"]))
        # Union des deux : un groupe sans prédiction donne des FN, sans objet des FP
        for acq, cls in sorted(keys):
            p = preds_all[(preds_all["acquisition_id"] == acq) & (preds_all["class"] == cls)]
            g = gt_all[(gt_all["acquisition_id"] == acq) & (gt_all["class"] == cls)]
            p, g = match_group(p, g, iou_threshold)
            pred_tables.append(p)
            gt_tables.append(g.assign(source=source))

    return pd.concat(pred_tables, ignore_index=True), pd.concat(gt_tables, ignore_index=True)
