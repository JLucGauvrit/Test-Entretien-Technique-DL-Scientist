"""Lance l'évaluation complète : charge, apparie, calcule les métriques et l'incertitude.

Usage, depuis backend/app::

    python run_evaluation.py

Les paramètres sont ceux de L{run_evaluation}() ; ils sont tous écrits dans config.json
à côté des résultats, pour pouvoir refaire exactement la même évaluation.

L{evaluate}() fait le calcul à partir des tables déjà appariées (l'appariement est l'étape
lente) : l'API l'appelle aussi, avec des tables gardées en cache.

@var CONFIDENCE_THRESHOLD: seuil de confiance de référence (celui de l'affirmation à vérifier).
@var MODELS: les deux modèles comparés.
@var CONDITION_BINS: découpage des conditions d'acquisition continues, sous la forme
    nom -> (colonne d'origine, bornes, libellés).
@var SLICES: colonnes utilisées pour les résultats par sous-groupe.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from evaluations.average_precision import average_precision_table
from evaluations.calibration import calibration_table
from evaluations.data_collect import CLASSES, default_data_dir, load_dataset
from evaluations.matching import IOU_THRESHOLD, match_dataset
from evaluations.metrics import metrics_at_threshold
from evaluations.operating_points import equivalent_thresholds, threshold_curves
from evaluations.uncertainty import N_BOOTSTRAP, SEED, bootstrap_difference
from evaluations.matrice_confusion import confusion_matrix

CONFIDENCE_THRESHOLD = 0.5   # seuil de confiance de référence (celui de l'affirmation à vérifier)
MODELS = ("baseline", "candidate")

# Conditions d'acquisition continues découpées en classes lisibles (bornes choisies sur la
# distribution du jeu fourni : ~75 % des images sans neige, ~50 % sans nuage).
CONDITION_BINS = {
    "gsd": ("gsd_m", [-np.inf, 0.35, 0.5, np.inf], ["≤ 0.35 m", "0.35–0.5 m", "> 0.5 m"]),
    "off_nadir": ("off_nadir_deg", [-np.inf, 10, 20, np.inf], ["≤ 10°", "10–20°", "> 20°"]),
    "snow": ("snow_cover_pct", [-np.inf, 0, 20, np.inf], ["0 %", "0–20 %", "> 20 %"]),
    "cloud": ("cloud_haze_pct", [-np.inf, 0, 20, np.inf], ["0 %", "0–20 %", "> 20 %"]),
}
SLICES = ("provider", "satellite", *CONDITION_BINS)  # découpages par sous-groupe


def default_results_dir() -> Path:
    """Donne le dossier de sortie à utiliser quand aucun n'est précisé.

    @return: C{RESULTS_DIR} si la variable d'environnement est définie (cas Docker : /results),
        sinon le dossier results/ du dépôt.
    """
    if "RESULTS_DIR" in os.environ:
        return Path(os.environ["RESULTS_DIR"])
    return Path(__file__).resolve().parents[2] / "results"


def as_thresholds(confidence_threshold: float | dict[str, float]) -> dict[str, float]:
    """Normalise le seuil de confiance en un seuil par modèle.

    @param confidence_threshold: seuil commun, ou dict modèle -> seuil.
    @return: toujours C{{"baseline": t_b, "candidate": t_c}}.
    @raise KeyError: dict auquel il manque un des deux modèles.
    """
    if isinstance(confidence_threshold, dict):
        return {model: float(confidence_threshold[model]) for model in MODELS}
    return {model: float(confidence_threshold) for model in MODELS}


def add_condition_bins(table: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les classes de conditions d'acquisition définies dans L{CONDITION_BINS}.

    @param table: table avec les métadonnées d'acquisition.
    @return: copie de la table avec les colonnes C{gsd}, C{off_nadir}, C{snow} et C{cloud}.
    """
    bins = {name: pd.cut(table[column], edges, labels=labels).astype(str)
            for name, (column, edges, labels) in CONDITION_BINS.items()}
    return table.assign(**bins)


def acquisition_table(predictions: pd.DataFrame, ground_truth: pd.DataFrame,
                      thresholds: dict[str, float], acquisitions: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par acquisition : objets, TP / FP / FN de chaque modèle et différences.

    Sert à trouver les images où les deux modèles divergent le plus, pour les regarder.

    @param predictions: table des prédictions appariées.
    @param ground_truth: table de vérité terrain appariée.
    @param thresholds: seuil de confiance de chaque modèle.
    @param acquisitions: métadonnées de toutes les acquisitions du jeu.
    @return: métadonnées, C{n_gt}, comptes suffixés par le modèle (ex. C{fp_candidate}),
        C{delta_found} et C{delta_fp} (candidate - baseline). Les acquisitions sans objet ni
        prédiction sont présentes, avec des comptes à 0.
    """
    per = metrics_at_threshold(predictions, ground_truth, thresholds, by=["acquisition_id", "source"])
    wide = per.pivot(index="acquisition_id", columns="source", values=["n_gt", "tp", "fp", "fn"])
    out = pd.DataFrame(index=wide.index)
    out["n_gt"] = wide[("n_gt", "baseline")]
    for model in MODELS:
        for count in ("tp", "fp", "fn"):
            out[f"{count}_{model}"] = wide[(count, model)]
    out = out.fillna(0).astype(int)
    out["delta_found"] = out["tp_candidate"] - out["tp_baseline"]
    out["delta_fp"] = out["fp_candidate"] - out["fp_baseline"]
    meta = acquisitions.set_index("acquisition_id")[
        ["site_id", "date", "provider", "satellite", "gsd_m", "off_nadir_deg",
         "snow_cover_pct", "cloud_haze_pct"]]
    out = meta.join(out, how="left")  # garde aussi les acquisitions sans objet ni prédiction
    counts = [c for c in out.columns if c not in meta.columns]
    out[counts] = out[counts].fillna(0).astype(int)
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return out.reset_index()


def slice_differences(predictions: pd.DataFrame, ground_truth: pd.DataFrame,
                      thresholds: dict[str, float], n_bootstrap: int, seed: int) -> pd.DataFrame:
    """Différence candidate - baseline avec intervalle à 95 %, par sous-groupe et par classe.

    Le bootstrap par site est refait dans chaque sous-groupe (sites présents dans le groupe).
    Avec beaucoup de sous-groupes, quelques intervalles excluent 0 par hasard : ces résultats
    servent à repérer des pistes, pas à conclure seuls.

    @param predictions: prédictions appariées, avec les colonnes de L{add_condition_bins}.
    @param ground_truth: vérité terrain appariée, avec les mêmes colonnes.
    @param thresholds: seuil de confiance de chaque modèle.
    @param n_bootstrap: nombre de tirages.
    @param seed: graine du générateur aléatoire.
    @return: colonnes de L{evaluations.uncertainty.bootstrap_difference}, plus C{slice} (type de
        découpage), C{group}, C{class}, C{n_sites} (sites avec au moins un objet) et C{n_gt}.
        Un groupe sans aucun objet de la classe est omis.
    """
    tables = []
    for column in SLICES:
        for group in sorted(ground_truth[column].dropna().unique()):
            p = predictions[predictions[column] == group]
            g = ground_truth[ground_truth[column] == group]
            for cls in (None, *CLASSES):
                gc = g if cls is None else g[g["class"] == cls]
                if gc.empty:
                    continue
                n_sites = gc["site_id"].nunique()
                n_gt = int((gc["source"] == "baseline").sum())
                tables.append(bootstrap_difference(p, g, thresholds, cls, n_bootstrap, seed)
                              .assign(slice=column, group=group, **{"class": cls or "all"},
                                      n_sites=n_sites, n_gt=n_gt))
    return pd.concat(tables, ignore_index=True)


def evaluate(predictions: pd.DataFrame, ground_truth: pd.DataFrame,
             acquisitions: pd.DataFrame,
             confidence_threshold: float | dict[str, float] = CONFIDENCE_THRESHOLD,
             n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED,
             curves: pd.DataFrame | None = None,
             iou_threshold: float = IOU_THRESHOLD) -> dict[str, pd.DataFrame]:
    """Calcule toutes les tables de résultats à partir des tables appariées.

    @param predictions: prédictions appariées par L{evaluations.matching.match_dataset}.
    @param ground_truth: vérité terrain appariée par la même fonction.
    @param acquisitions: métadonnées de toutes les acquisitions du jeu.
    @param confidence_threshold: seuil commun, ou dict modèle -> seuil.
    @param n_bootstrap: nombre de tirages du bootstrap.
    @param seed: graine du générateur aléatoire.
    @param curves: courbes par seuil déjà calculées
        (L{evaluations.operating_points.threshold_curves}), pour éviter de les recalculer quand
        seul le seuil de confiance change.
    @param iou_threshold: seuil d'IoU utilisé pour l'appariement des tables, repris par la matrice
        de confusion.
    @return: dictionnaire nom -> table :

        - C{metrics_overall}, C{metrics_by_class}, C{metrics_by_slice} : métriques aux seuils
          choisis, au global, par classe et par sous-groupe ;
        - C{metrics_by_threshold} : courbes par seuil ;
        - C{bootstrap_difference}, C{bootstrap_by_slice} : différences avec intervalle à 95 % ;
        - C{operating_points} : seuils du candidate équivalents au baseline ;
        - C{metrics_by_acquisition} : une ligne par image ;
        - C{confusion_matrix} : vraie classe / classe prédite, par modèle et par fournisseur ;
        - C{average_precision} : AP par classe et mAP, indépendants des seuils choisis ;
        - C{calibration} : part de détections correctes par tranche de score.
    """
    thresholds = as_thresholds(confidence_threshold)
    predictions = add_condition_bins(predictions)
    ground_truth = add_condition_bins(ground_truth)
    if curves is None:
        curves = threshold_curves(predictions, ground_truth)

    # 1. Métriques aux seuils choisis : global, par classe, par sous-groupe
    overall = metrics_at_threshold(predictions, ground_truth, thresholds, by=["source"])
    by_class = metrics_at_threshold(predictions, ground_truth, thresholds)
    by_slice = pd.concat(
        [metrics_at_threshold(predictions, ground_truth, thresholds, by=["source", col])
         .rename(columns={col: "group"}).assign(slice=col) for col in SLICES],
        ignore_index=True)

    # 2. Incertitude de la différence candidate - baseline (bootstrap par site)
    bootstrap = pd.concat(
        [bootstrap_difference(predictions, ground_truth, thresholds, cls,
                              n_bootstrap, seed).assign(**{"class": cls or "all"})
         for cls in (None, *CLASSES)],
        ignore_index=True)
    bootstrap_by_slice = slice_differences(predictions, ground_truth, thresholds, n_bootstrap, seed)

    # 3. Seuils du candidate qui égalent le baseline (charge analyste, précision, rappel)
    operating_points = equivalent_thresholds(curves, thresholds["baseline"])

    # 4. Matrice de confusion : véhicules bien localisés mais mal classés
    confusion = confusion_matrix(predictions, ground_truth, thresholds, iou_threshold)

    # 5. Qualité des scores, sur toutes les prédictions (aucun seuil de confiance)
    ap = average_precision_table(predictions, ground_truth)
    calibration = calibration_table(predictions)

    return {
        "metrics_overall": overall, "metrics_by_class": by_class, "metrics_by_slice": by_slice,
        "metrics_by_threshold": curves, "bootstrap_difference": bootstrap,
        "bootstrap_by_slice": bootstrap_by_slice, "operating_points": operating_points,
        "metrics_by_acquisition": acquisition_table(predictions, ground_truth, thresholds,
                                                    acquisitions),
        "confusion_matrix": confusion, "average_precision": ap, "calibration": calibration,
    }


def write_results(tables: dict[str, pd.DataFrame], config: dict, results_dir: Path,
                  predictions: pd.DataFrame | None = None,
                  ground_truth: pd.DataFrame | None = None) -> Path:
    """Écrit un CSV par table et le fichier config.json.

    @param tables: résultat de L{evaluate}.
    @param config: paramètres de l'évaluation, voir L{make_config}.
    @param results_dir: dossier de sortie, créé si besoin ; les fichiers de même nom sont écrasés.
    @param predictions: si fournie, écrite sans géométrie dans matched_predictions.csv.
    @param ground_truth: si fournie, écrite sans géométrie dans matched_ground_truth.csv.
    @return: C{results_dir}.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    tables = dict(tables)
    if predictions is not None:
        tables["matched_predictions"] = predictions.drop(columns="geometry")
    if ground_truth is not None:
        tables["matched_ground_truth"] = ground_truth.drop(columns="geometry")
    for name, table in tables.items():
        table.to_csv(results_dir / f"{name}.csv", index=False)
    (results_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    return results_dir


def make_config(data_dir: Path, summary: dict, iou_threshold: float,
                confidence_threshold: float | dict[str, float], n_bootstrap: int, seed: int) -> dict:
    """Rassemble tout ce qu'il faut pour refaire la même évaluation.

    @param data_dir: dossier du jeu évalué.
    @param summary: résumé du jeu, voir L{evaluations.data_collect.Dataset.summary}.
    @param iou_threshold: seuil d'IoU de l'appariement.
    @param confidence_threshold: seuil commun, ou dict modèle -> seuil.
    @param n_bootstrap: nombre de tirages du bootstrap.
    @param seed: graine du générateur aléatoire.
    @return: dictionnaire sérialisable en JSON, daté en UTC.
    """
    return {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_dir": str(data_dir),
        "iou_threshold": iou_threshold,
        "confidence_threshold": as_thresholds(confidence_threshold),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "dataset": summary,
    }


def run_evaluation(data_dir: Path | None = None, results_dir: Path | None = None,
                   iou_threshold: float = IOU_THRESHOLD,
                   confidence_threshold: float | dict[str, float] = CONFIDENCE_THRESHOLD,
                   n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Évalue baseline et candidate de bout en bout et écrit les résultats sur disque.

    @param data_dir: dossier du jeu ; None = L{evaluations.data_collect.default_data_dir}.
    @param results_dir: dossier de sortie ; None = L{default_results_dir}.
    @param iou_threshold: IoU minimale pour accepter un appariement.
    @param confidence_threshold: seuil commun, ou C{{"baseline": ..., "candidate": ...}}.
    @param n_bootstrap: nombre de tirages du bootstrap.
    @param seed: graine du générateur aléatoire.
    @return: C{config} et les tables principales (C{overall}, C{by_class}, C{bootstrap}) sous
        forme de listes de dictionnaires. Les autres tables sont dans les CSV.
    @raise ValueError: données non conformes.
    @raise OSError: fichier introuvable ou dossier de sortie non accessible en écriture.
    """
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    results_dir = Path(results_dir) if results_dir else default_results_dir()

    dataset = load_dataset(data_dir)
    predictions, ground_truth = match_dataset(dataset, iou_threshold)
    tables = evaluate(predictions, ground_truth, dataset.acquisitions,
                      confidence_threshold, n_bootstrap, seed, iou_threshold=iou_threshold)
    config = make_config(data_dir, dataset.summary(), iou_threshold, confidence_threshold,
                         n_bootstrap, seed)
    write_results(tables, config, results_dir, predictions, ground_truth)

    return {"config": config,
            "overall": tables["metrics_overall"].to_dict("records"),
            "by_class": tables["metrics_by_class"].to_dict("records"),
            "bootstrap": tables["bootstrap_difference"].to_dict("records")}


if __name__ == "__main__":
    result = run_evaluation()
    print(pd.DataFrame(result["overall"]).to_string(index=False))
    print(pd.DataFrame(result["bootstrap"]).to_string(index=False))
