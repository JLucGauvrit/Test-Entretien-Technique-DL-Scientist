"""API d'évaluation baseline vs candidate.

Tout le calcul est dans le package evaluations/ et dans run_evaluation.evaluate ; l'API
ne fait que choisir le jeu de données, garder en cache l'appariement (workspace.py) et
mettre les tables en JSON. Une évaluation lancée par POST /evaluations est aussi écrite
sur disque (RESULTS_DIR/evaluations/<id>/), téléchargeable en .zip.
"""

import json
import logging
import re
import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import workspace
from evaluations.matching import IOU_THRESHOLD
from evaluations.uncertainty import N_BOOTSTRAP, SEED
from run_evaluation import CONFIDENCE_THRESHOLD, default_results_dir, evaluate, make_config, write_results

log = logging.getLogger("uvicorn.error")
_EVALUATION_ID = re.compile(r"^[\w-]+$")  # pas de "." : interdit de remonter avec ../
# tables renvoyées en JSON (les courbes ont leur propre route, les tables appariées
# ne sont que dans l'archive)
RESPONSE_TABLES = ("metrics_overall", "metrics_by_class", "metrics_by_slice", "bootstrap_difference",
                   "bootstrap_by_slice", "operating_points", "metrics_by_acquisition")


def _warm_up() -> None:
    """Calcule l'appariement du jeu fourni dès le démarrage (≈ 45 s), sans bloquer l'API."""
    try:
        workspace.get_matched(workspace.DEFAULT_ID, IOU_THRESHOLD)
        log.info("Appariement du jeu par défaut prêt (IoU %s)", IOU_THRESHOLD)
    except Exception as error:  # pas de data/ (ex. image seule) : l'API reste utilisable
        log.warning("Pré-calcul du jeu par défaut impossible : %s", error)


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="Detector evaluation API", lifespan=lifespan)


def records(table: pd.DataFrame) -> list[dict]:
    """DataFrame -> liste de dicts JSON (NaN -> null, dates ISO)."""
    return json.loads(table.to_json(orient="records", date_format="iso", force_ascii=False))


def _dataset_or_404(dataset_id: str):
    try:
        return workspace.get_dataset(dataset_id)
    except workspace.UnknownDataset:
        raise HTTPException(404, f"Jeu de données inconnu : {dataset_id}") from None
    except (ValueError, OSError) as error:
        raise HTTPException(422, str(error)) from error


def _matched_or_404(dataset_id: str, iou_threshold: float) -> workspace.Matched:
    _dataset_or_404(dataset_id)
    return workspace.get_matched(dataset_id, iou_threshold)


# --- santé et jeux de données ---------------------------------------------------------

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/datasets")
def list_datasets() -> list[dict]:
    """Jeux disponibles ; matched_iou = seuils d'IoU dont l'appariement est déjà en cache."""
    return workspace.list_datasets()


@app.post("/datasets")
def upload_dataset(file: UploadFile) -> dict:
    """Reçoit un .zip au format de data/, le valide et renvoie son identifiant et son résumé."""
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(400, "Envoyer une archive .zip au même format que data/")
    try:
        dataset_id, summary = workspace.save_upload(file.file, file.filename)
    except (ValueError, OSError) as error:
        raise HTTPException(422, str(error)) from error
    return {"dataset_id": dataset_id, **summary}


@app.get("/datasets/{dataset_id}/summary")
def dataset_summary(dataset_id: str) -> dict:
    """Nombre d'acquisitions, de sites, d'objets par source et classe, avertissements."""
    return _dataset_or_404(dataset_id).summary()


@app.get("/datasets/{dataset_id}/acquisitions")
def dataset_acquisitions(dataset_id: str) -> list[dict]:
    """Métadonnées des acquisitions (acquisitions.csv)."""
    return records(_dataset_or_404(dataset_id).acquisitions)


@app.get("/datasets/{dataset_id}/curves")
def threshold_curves(dataset_id: str,
                     iou_threshold: float = Query(IOU_THRESHOLD, gt=0, le=1)) -> dict:
    """Rappel, précision, TP, FP par seuil de confiance (pas de 0,01), par modèle et classe,
    et histogrammes des scores des TP / FP. Ne dépend que du seuil d'IoU."""
    matched = _matched_or_404(dataset_id, iou_threshold)
    return {"n_acquisitions": len(matched.dataset.acquisitions),
            "curves": records(matched.curves),
            "score_histograms": records(matched.histograms)}


def _rings(geometry) -> list[list[list[float]]]:
    """Contours extérieurs d'un (Multi)Polygon, arrondis au cm."""
    parts = getattr(geometry, "geoms", [geometry])
    return [[[round(x, 2), round(y, 2)] for x, y in part.exterior.coords]
            for part in parts if part.geom_type == "Polygon" and not part.is_empty]


@app.get("/datasets/{dataset_id}/acquisitions/{acquisition_id}/detections")
def acquisition_detections(dataset_id: str, acquisition_id: str,
                           iou_threshold: float = Query(IOU_THRESHOLD, gt=0, le=1),
                           baseline_threshold: float = Query(CONFIDENCE_THRESHOLD, ge=0, le=1),
                           candidate_threshold: float = Query(CONFIDENCE_THRESHOLD, ge=0, le=1)) -> dict:
    """Objets et prédictions d'une acquisition, en mètres autour du centre du site, avec leur
    statut à ces seuils : objets found / missed, prédictions TP / FP / below (sous le seuil)."""
    matched = _matched_or_404(dataset_id, iou_threshold)
    acquisitions = matched.dataset.acquisitions
    meta = acquisitions[acquisitions["acquisition_id"] == acquisition_id]
    if meta.empty:
        raise HTTPException(404, f"Acquisition inconnue : {acquisition_id}")
    thresholds = {"baseline": baseline_threshold, "candidate": candidate_threshold}

    out = {"acquisition": records(meta)[0], "thresholds": thresholds}
    predictions = matched.predictions[matched.predictions["acquisition_id"] == acquisition_id]
    ground_truth = matched.ground_truth[matched.ground_truth["acquisition_id"] == acquisition_id]
    for model, threshold in thresholds.items():
        gt = ground_truth[ground_truth["source"] == model]
        found = gt["matched_score"] >= threshold
        pred = predictions[predictions["source"] == model]
        kept = pred["score"] >= threshold
        status = pd.Series("below", index=pred.index).mask(kept & pred["is_tp"], "TP") \
                                                      .mask(kept & ~pred["is_tp"], "FP")
        out[model] = {
            "ground_truth": [{"class": c, "status": "found" if f else "missed",
                              "matched_score": None if pd.isna(s) else round(float(s), 4),
                              "rings": _rings(g)}
                             for c, f, s, g in zip(gt["class"], found, gt["matched_score"], gt["geometry"])],
            "predictions": [{"class": c, "score": round(float(s), 4), "iou": round(float(i), 3),
                             "status": st, "rings": _rings(g)}
                            for c, s, i, st, g in zip(pred["class"], pred["score"], pred["iou"],
                                                      status, pred["geometry"])],
        }
    return out


# --- évaluations -----------------------------------------------------------------------

class EvaluationRequest(BaseModel):
    dataset_id: str = workspace.DEFAULT_ID
    iou_threshold: float = Field(IOU_THRESHOLD, gt=0, le=1)
    baseline_threshold: float = Field(CONFIDENCE_THRESHOLD, ge=0, le=1)
    candidate_threshold: float = Field(CONFIDENCE_THRESHOLD, ge=0, le=1)
    n_bootstrap: int = Field(N_BOOTSTRAP, ge=100, le=20_000)
    seed: int = SEED


def _evaluations_dir():
    return default_results_dir() / "evaluations"


@app.post("/evaluations")
def create_evaluation(request: EvaluationRequest) -> dict:
    """Évaluation complète : métriques aux seuils choisis (un par modèle), différences avec
    intervalle à 95 % (bootstrap par site), sous-groupes, points de fonctionnement
    équivalents et table par acquisition. Résultats écrits sur disque."""
    matched = _matched_or_404(request.dataset_id, request.iou_threshold)
    thresholds = {"baseline": request.baseline_threshold, "candidate": request.candidate_threshold}
    tables = evaluate(matched.predictions, matched.ground_truth, matched.dataset.acquisitions,
                      thresholds, request.n_bootstrap, request.seed, curves=matched.curves)

    evaluation_id = f"{datetime.now():%Y%m%d-%H%M%S}-{request.dataset_id}-{uuid.uuid4().hex[:4]}"
    config = make_config(workspace.dataset_dir(request.dataset_id), matched.dataset.summary(),
                         request.iou_threshold, thresholds, request.n_bootstrap, request.seed)
    config = {"evaluation_id": evaluation_id, "dataset_id": request.dataset_id, **config}
    write_results(tables, config, _evaluations_dir() / evaluation_id,
                  matched.predictions, matched.ground_truth)

    return {"evaluation_id": evaluation_id, "config": config,
            **{name: records(tables[name]) for name in RESPONSE_TABLES}}


@app.get("/evaluations")
def list_evaluations() -> list[dict]:
    """Évaluations déjà lancées (contenu de leur config.json), de la plus récente à la plus ancienne."""
    root = _evaluations_dir()
    if not root.is_dir():
        return []
    configs = [json.loads(p.read_text(encoding="utf-8")) for p in root.glob("*/config.json")]
    return sorted(configs, key=lambda c: c.get("date_utc", ""), reverse=True)


@app.get("/evaluations/{evaluation_id}/archive")
def evaluation_archive(evaluation_id: str) -> FileResponse:
    """Tous les CSV et le config.json d'une évaluation, en .zip."""
    folder = _evaluations_dir() / evaluation_id
    if not _EVALUATION_ID.match(evaluation_id) or not (folder / "config.json").is_file():
        raise HTTPException(404, f"Évaluation inconnue : {evaluation_id}")
    archive = folder.parent / f"{evaluation_id}.zip"
    if not archive.is_file():
        shutil.make_archive(str(archive.with_suffix("")), "zip", folder)
    return FileResponse(archive, media_type="application/zip", filename=archive.name)
