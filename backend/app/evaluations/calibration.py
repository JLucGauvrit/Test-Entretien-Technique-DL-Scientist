"""Calibration : le score annoncé par un modèle correspond-il à la réalité ?

On range les prédictions par tranche de score (0,5 à 0,6, puis 0,6 à 0,7...) et on calcule
dans chaque tranche la part de détections correctes. Un modèle bien calibré a raison environ
55 % du temps quand il annonce 0,55. En dessous, il est trop confiant ; au-dessus, trop
prudent.

Une mauvaise calibration ne veut pas dire que le modèle détecte moins bien. Elle veut dire
qu'un même seuil n'a pas le même effet sur deux modèles.

@var ALL_CLASSES: valeur de la colonne C{class} pour les lignes toutes classes confondues.
@var BIN_WIDTH: largeur d'une tranche de score par défaut.
"""

import numpy as np
import pandas as pd

ALL_CLASSES = "all"
BIN_WIDTH = 0.1


def score_bin_start(scores: pd.Series, bin_width: float) -> np.ndarray:
    """Range chaque score dans une tranche et donne la borne basse de cette tranche.

    Une tranche contient sa borne basse mais pas sa borne haute, sauf la dernière qui contient
    aussi 1. Avec des tranches de 0,1 : 0,58 donne 0,5 ; 0,6 donne 0,6 ; 1 donne 0,9.

    @param scores: scores entre 0 et 1.
    @param bin_width: largeur d'une tranche ; elle doit diviser 1 (0,1 ; 0,05 ; 0,02...).
    @return: une borne basse par score, dans le même ordre.
    """
    n_bins = round(1 / bin_width)
    edges = np.round(np.linspace(0, 1, n_bins + 1), 4)  # 0 ; 0,1 ; 0,2 ... 1
    bin_number = np.digitize(scores, edges) - 1         # digitize numérote à partir de 1
    bin_number = np.minimum(bin_number, n_bins - 1)     # le score 1 va dans la dernière tranche
    return edges[bin_number]


def _calibration_by(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Compte les prédictions et les TP de chaque tranche, pour chaque groupe de C{by}.

    @param table: prédictions avec les colonnes C{bin_start}, C{score} et C{is_tp}.
    @param by: colonnes de regroupement, en plus de la tranche.
    @return: une ligne par groupe et par tranche non vide, avec C{n}, C{tp}, C{mean_score} et
        C{precision}.
    """
    out = table.groupby([*by, "bin_start"]).agg(
        n=("score", "size"), tp=("is_tp", "sum"), mean_score=("score", "mean")).reset_index()
    out["precision"] = out["tp"] / out["n"]
    return out


def calibration_table(predictions: pd.DataFrame, bin_width: float = BIN_WIDTH) -> pd.DataFrame:
    """Score moyen et part de détections correctes par tranche de score.

    Toutes les prédictions sont utilisées, sans filtre sur le score. Les tranches sont celles de
    L{score_bin_start}.

    @param predictions: prédictions appariées par L{evaluations.matching.match_dataset}.
    @param bin_width: largeur d'une tranche de score.
    @return: colonnes C{source}, C{class} (L{ALL_CLASSES} en premier), C{bin_start} (borne basse),
        C{n} (prédictions), C{tp}, C{mean_score} et C{precision} (C{tp / n}). Les tranches vides
        ne sont pas présentes.
    """
    table = predictions.assign(bin_start=score_bin_start(predictions["score"], bin_width))

    overall = _calibration_by(table, ["source"])
    overall.insert(1, "class", ALL_CLASSES)
    by_class = _calibration_by(table, ["source", "class"])
    
    return pd.concat([overall, by_class], ignore_index=True)
