"""Lance l'évaluation complète : charge, apparie, calcule les métriques et l'incertitude.

Usage (depuis backend/app) :  python run_evaluation.py
Les paramètres sont ceux de run_evaluation() ; ils sont tous écrits dans config.json
à côté des résultats, pour pouvoir refaire exactement la même évaluation.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from evaluations.data_collect import CLASSES, default_data_dir, load_dataset
from evaluations.matching import IOU_THRESHOLD, match_dataset
from evaluations.metrics import metrics_at_threshold, metrics_by_threshold
from evaluations.uncertainty import N_BOOTSTRAP, SEED, bootstrap_difference

CONFIDENCE_THRESHOLD = 0.5   # seuil de confiance de référence (celui de l'affirmation à vérifier)
SLICES = ("provider", "satellite")  # découpages par sous-groupe


def default_results_dir() -> Path:
    """RESULTS_DIR si défini (cas Docker : /results), sinon le dossier results/ du dépôt."""
    if "RESULTS_DIR" in os.environ:
        return Path(os.environ["RESULTS_DIR"])
    return Path(__file__).resolve().parents[2] / "results"


def run_evaluation(data_dir: Path | None = None, results_dir: Path | None = None,
                   iou_threshold: float = IOU_THRESHOLD,
                   confidence_threshold: float = CONFIDENCE_THRESHOLD,
                   n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Évalue baseline et candidate, écrit les résultats dans results_dir et les renvoie."""
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    results_dir = Path(results_dir) if results_dir else default_results_dir()
    results_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(data_dir)
    predictions, ground_truth = match_dataset(dataset, iou_threshold)

    # 1. Métriques au seuil de référence : global, par classe, par sous-groupe
    overall = metrics_at_threshold(predictions, ground_truth, confidence_threshold, by=["source"])
    by_class = metrics_at_threshold(predictions, ground_truth, confidence_threshold)
    by_slice = pd.concat(
        [metrics_at_threshold(predictions, ground_truth, confidence_threshold, by=["source", col])
         .rename(columns={col: "group"}).assign(slice=col) for col in SLICES],
        ignore_index=True)

    # 2. Courbes en fonction du seuil de confiance (pour choisir / justifier le seuil)
    curves = metrics_by_threshold(predictions, ground_truth)

    # 3. Incertitude de la différence candidate - baseline (bootstrap par site)
    bootstrap = pd.concat(
        [bootstrap_difference(predictions, ground_truth, confidence_threshold, cls,
                              n_bootstrap, seed).assign(**{"class": cls or "all"})
         for cls in (None, *CLASSES)],
        ignore_index=True)

    # 4. Écriture (sans la colonne geometry, trop lourde pour un CSV)
    tables = {
        "metrics_overall": overall, "metrics_by_class": by_class, "metrics_by_slice": by_slice,
        "metrics_by_threshold": curves, "bootstrap_difference": bootstrap,
        "matched_predictions": predictions.drop(columns="geometry"),
        "matched_ground_truth": ground_truth.drop(columns="geometry"),
    }
    for name, table in tables.items():
        table.to_csv(results_dir / f"{name}.csv", index=False)

    config = {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_dir": str(data_dir),
        "iou_threshold": iou_threshold,
        "confidence_threshold": confidence_threshold,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "dataset": dataset.summary(),
    }
    (results_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))

    return {"config": config, "overall": overall.to_dict("records"),
            "by_class": by_class.to_dict("records"), "bootstrap": bootstrap.to_dict("records")}


if __name__ == "__main__":
    result = run_evaluation()
    print(pd.DataFrame(result["overall"]).to_string(index=False))
    print(pd.DataFrame(result["bootstrap"]).to_string(index=False))
