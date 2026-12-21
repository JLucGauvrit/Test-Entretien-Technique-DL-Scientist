"""Points de fonctionnement : à quel seuil comparer le candidate au baseline ?

Les scores de deux modèles ne sont pas calibrés entre eux : comparer les deux au même
seuil (0,5) mélange un vrai gain de détection et un simple décalage des scores. Or
chaque version livrée a SON seuil chez le client. On fixe donc le baseline à son seuil
de production et on cherche le seuil du candidate qui égalise un critère opérationnel :

- same_fp        : même charge analyste (autant de fausses alertes que le baseline),
                   on regarde alors le rappel gagné ou perdu ;
- same_precision : même précision, idem ;
- same_recall    : même rappel, on regarde alors les fausses alertes économisées ;
- same_threshold : même seuil numérique (la comparaison du collègue), pour référence.
"""

import numpy as np
import pandas as pd

from .metrics import metrics_by_threshold

FINE_THRESHOLDS = tuple(np.round(np.arange(0.01, 1.0, 0.01), 2))
ALL_CLASSES = "all"
CRITERIA = ("same_threshold", "same_fp", "same_precision", "same_recall")


def threshold_curves(predictions: pd.DataFrame, ground_truth: pd.DataFrame,
                     thresholds=FINE_THRESHOLDS) -> pd.DataFrame:
    """Métriques par seuil, par source et par classe, plus une classe "all" (toutes classes)."""
    by_class = metrics_by_threshold(predictions, ground_truth, thresholds, by=("source", "class"))
    overall = metrics_by_threshold(predictions, ground_truth, thresholds, by=("source",))
    overall.insert(1, "class", ALL_CLASSES)
    return pd.concat([overall, by_class], ignore_index=True)


def _nearest(index: pd.Index, value: float) -> float:
    return float(index[np.abs(np.asarray(index) - value).argmin()])


def equivalent_thresholds(curves: pd.DataFrame, reference_threshold: float,
                          reference: str = "baseline", other: str = "candidate") -> pd.DataFrame:
    """Pour chaque classe et chaque critère, seuil de `other` qui égale `reference`.

    `curves` vient de threshold_curves. Les seuils sont pris sur sa grille : le seuil de
    référence est arrondi au plus proche. threshold vaut NaN si aucun seuil de la grille
    ne satisfait le critère (ex. le candidate n'atteint jamais le rappel du baseline).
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
    """
    edges = np.round(np.arange(0.0, 1.0 + bin_width, bin_width), 4)
    table = predictions.assign(
        status=np.where(predictions["is_tp"], "TP", "FP"),
        bin_start=edges[np.clip(np.digitize(predictions["score"], edges) - 1, 0, len(edges) - 2)])
    return (table.groupby(["source", "class", "status", "bin_start"]).size()
            .rename("count").reset_index())
