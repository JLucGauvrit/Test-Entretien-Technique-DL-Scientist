"""Métriques de détection à partir des tables produites par matching.match_dataset.

Rappel : un objet de vérité terrain est « trouvé » au seuil t si la prédiction qui lui
est appariée a un score >= t (colonne matched_score).
Précision : parmi les prédictions de score >= t, part de celles qui sont des TP (is_tp).
Comme l'appariement est fait du score le plus haut au plus bas, ces deux calculs sont
exactement ceux qu'on obtiendrait en réappariant seulement les prédictions >= t.
"""

import numpy as np
import pandas as pd

DEFAULT_BY = ("source", "class")
DEFAULT_THRESHOLDS = tuple(np.round(np.arange(0.05, 1.0, 0.05), 2))


def _per_row_threshold(table: pd.DataFrame, threshold: float | dict[str, float]):
    """Seuil unique, ou un seuil par modèle ({"baseline": 0.5, "candidate": 0.7})."""
    if isinstance(threshold, dict):
        return table["source"].map(threshold).astype(float)
    return threshold


def metrics_at_threshold(predictions: pd.DataFrame, ground_truth: pd.DataFrame,
                         threshold: float | dict[str, float], by=DEFAULT_BY) -> pd.DataFrame:
    """TP, FP, FN, rappel et précision à un seuil de confiance, pour chaque groupe de `by`.

    `threshold` : un seuil commun, ou un dict source -> seuil. Chaque version livrée a son
    propre seuil chez le client, donc on doit pouvoir comparer les modèles à des seuils
    différents (ex. à charge analyste égale).
    `by` peut contenir n'importe quelle colonne commune aux deux tables :
    source, class, site_id, provider, satellite, snow_cover_pct...
    """
    by = list(by)
    kept = predictions[predictions["score"] >= _per_row_threshold(predictions, threshold)]

    n_gt = ground_truth.groupby(by).size()
    found = ground_truth[ground_truth["matched_score"]
                         >= _per_row_threshold(ground_truth, threshold)].groupby(by).size()
    tp = kept[kept["is_tp"]].groupby(by).size()
    fp = kept[~kept["is_tp"]].groupby(by).size()

    out = pd.concat({"n_gt": n_gt, "found": found, "tp": tp, "fp": fp}, axis=1)
    out = out.fillna(0).astype(int)
    out["fn"] = out["n_gt"] - out["found"]
    # groupe sans objet de vérité terrain ou sans prédiction : métrique non définie (NaN)
    out["recall"] = (out["found"] / out["n_gt"]).where(out["n_gt"] > 0)
    out["precision"] = (out["tp"] / (out["tp"] + out["fp"])).where(out["tp"] + out["fp"] > 0)
    return out.reset_index()


def metrics_by_threshold(predictions: pd.DataFrame, ground_truth: pd.DataFrame,
                         thresholds=DEFAULT_THRESHOLDS, by=DEFAULT_BY) -> pd.DataFrame:
    """Mêmes métriques pour une série de seuils (courbes rappel / précision)."""
    tables = [metrics_at_threshold(predictions, ground_truth, t, by).assign(threshold=t)
              for t in thresholds]
    return pd.concat(tables, ignore_index=True)


def compare_models(table: pd.DataFrame, keys=("class", "threshold")) -> pd.DataFrame:
    """Met baseline et candidate côte à côte et calcule la différence candidate - baseline.

    `table` vient de metrics_at_threshold / metrics_by_threshold (avec la colonne source).
    """
    keys = list(keys)
    wide = table.pivot_table(index=keys, columns="source", values=["recall", "precision"])
    out = pd.DataFrame(index=wide.index)
    for metric in ("recall", "precision"):
        out[f"{metric}_baseline"] = wide[(metric, "baseline")]
        out[f"{metric}_candidate"] = wide[(metric, "candidate")]
        out[f"{metric}_delta"] = out[f"{metric}_candidate"] - out[f"{metric}_baseline"]
    return out.reset_index()
