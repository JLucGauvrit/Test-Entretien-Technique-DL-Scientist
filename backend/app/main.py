"""API d'évaluation baseline vs candidate.

Tout le calcul est dans le package L{evaluations} et dans L{run_evaluation.evaluate} ; l'API
ne fait que choisir le jeu de données, garder en cache l'appariement (L{workspace}) et
mettre les tables en JSON. Une évaluation lancée par POST /evaluations est aussi écrite
sur disque (RESULTS_DIR/evaluations/<id>/), téléchargeable en .zip.

Codes d'erreur : 400 (mauvais type de fichier), 403 (suppression du jeu fourni), 404 (identifiant inconnu), 422 (paramètre
ou données non conformes).

Dans les docstrings des routes, le caractère C{\\f} marque la fin du texte repris par
Swagger (/docs) : les champs C{@param} qui suivent ne servent qu'à cette documentation.

@var log: journal d'uvicorn.
@var _EVALUATION_ID: forme acceptée pour un identifiant d'évaluation (sans point, donc sans ../).
@var RESPONSE_TABLES: tables renvoyées en JSON par L{create_evaluation}.
@var app: application FastAPI, lancée par C{uvicorn main:app}.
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
                   "bootstrap_by_slice", "operating_points", "metrics_by_acquisition",
                   "confusion_matrix", "average_precision", "calibration")


def _warm_up() -> None:
    """Calcule l'appariement du jeu fourni dès le démarrage (≈ 45 s), sans bloquer l'API.

    Un échec (par exemple si data/ est absent) est seulement journalisé.
    """
    try:
        workspace.get_matched(workspace.DEFAULT_ID, IOU_THRESHOLD)
        log.info("Appariement du jeu par défaut prêt (IoU %s)", IOU_THRESHOLD)
    except Exception as error:  # pas de data/ (ex. image seule) : l'API reste utilisable
        log.warning("Pré-calcul du jeu par défaut impossible : %s", error)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Cycle de vie de l'application : lance L{_warm_up} dans un thread au démarrage.

    @param _: application FastAPI (non utilisée).
    """
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="Detector evaluation API", lifespan=lifespan)


def records(table: pd.DataFrame) -> list[dict]:
    """Convertit une table en données sérialisables en JSON.

    @param table: table à convertir.
    @return: un dictionnaire par ligne (NaN -> null, dates au format ISO).
    """
    return json.loads(table.to_json(orient="records", date_format="iso", force_ascii=False))


def _dataset_or_404(dataset_id: str):
    """Charge un jeu de données et traduit les erreurs en réponses HTTP.

    @param dataset_id: identifiant du jeu.
    @return: le jeu chargé (L{evaluations.data_collect.Dataset}).
    @raise HTTPException: 404 si le jeu est inconnu, 422 si ses données ne sont pas conformes.
    """
    try:
        return workspace.get_dataset(dataset_id)
    except workspace.UnknownDataset:
        raise HTTPException(404, f"Jeu de données inconnu : {dataset_id}") from None
    except (ValueError, OSError) as error:
        raise HTTPException(422, str(error)) from error


def _matched_or_404(dataset_id: str, iou_threshold: float) -> workspace.Matched:
    """Renvoie l'appariement d'un jeu (calculé ou en cache), avec les mêmes erreurs HTTP que
    L{_dataset_or_404}.

    @param dataset_id: identifiant du jeu.
    @param iou_threshold: seuil d'IoU de l'appariement.
    @return: tables appariées, courbes et histogrammes.
    @raise HTTPException: 404 si le jeu est inconnu, 422 si ses données ne sont pas conformes.
    """
    _dataset_or_404(dataset_id)
    return workspace.get_matched(dataset_id, iou_threshold)


# --- santé et jeux de données ---------------------------------------------------------

@app.get("/health")
def health() -> dict:
    """Indique que l'API répond (utilisé par les smoke tests de la CI).
    \f
    @return: C{{"status": "ok"}}.
    """
    return {"status": "ok"}


@app.get("/datasets")
def list_datasets() -> list[dict]:
    """Jeux disponibles ; matched_iou = seuils d'IoU dont l'appariement est déjà en cache.
    \f
    @return: voir L{workspace.list_datasets}.
    """
    return workspace.list_datasets()


@app.post("/datasets")
def upload_dataset(file: UploadFile) -> dict:
    """Reçoit un .zip au format de data/, le valide et renvoie son identifiant et son résumé.
    \f
    @param file: archive envoyée en multipart.
    @return: C{dataset_id} et les champs du résumé du jeu.
    @raise HTTPException: 400 si l'extension n'est pas .zip, 422 si le contenu n'est pas conforme.
    """
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(400, "Envoyer une archive .zip au même format que data/")
    try:
        dataset_id, summary = workspace.save_upload(file.file, file.filename)
    except (ValueError, OSError) as error:
        raise HTTPException(422, str(error)) from error
    return {"dataset_id": dataset_id, **summary}


@app.delete("/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> dict:
    """Supprime un jeu déposé (le jeu fourni ne peut pas l'être).
    \f
    @param dataset_id: identifiant du jeu.
    @return: C{dataset_id} du jeu supprimé.
    @raise HTTPException: 403 pour le jeu fourni, 404 si le jeu est inconnu.
    """
    try:
        workspace.delete_dataset(dataset_id)
    except PermissionError as error:
        raise HTTPException(403, str(error)) from error
    except workspace.UnknownDataset:
        raise HTTPException(404, f"Jeu de données inconnu : {dataset_id}") from None
    return {"dataset_id": dataset_id}


@app.get("/datasets/{dataset_id}/summary")
def dataset_summary(dataset_id: str) -> dict:
    """Nombre d'acquisitions, de sites, d'objets par source et classe, avertissements.
    \f
    @param dataset_id: identifiant du jeu, C{default} pour le jeu fourni.
    @return: voir L{evaluations.data_collect.Dataset.summary}.
    """
    return _dataset_or_404(dataset_id).summary()


@app.get("/datasets/{dataset_id}/acquisitions")
def dataset_acquisitions(dataset_id: str) -> list[dict]:
    """Métadonnées des acquisitions (acquisitions.csv).
    \f
    @param dataset_id: identifiant du jeu, C{default} pour le jeu fourni.
    @return: un dictionnaire par acquisition.
    """
    return records(_dataset_or_404(dataset_id).acquisitions)


@app.get("/datasets/{dataset_id}/curves")
def threshold_curves(dataset_id: str,
                     iou_threshold: float = Query(IOU_THRESHOLD, gt=0, le=1)) -> dict:
    """Rappel, précision, F1, TP, FP par seuil de confiance (pas de 0,01), par modèle et classe,
    et histogrammes des scores des TP / FP. Ne dépend que du seuil d'IoU.
    \f
    @param dataset_id: identifiant du jeu, C{default} pour le jeu fourni.
    @param iou_threshold: seuil d'IoU de l'appariement.
    @return: C{n_acquisitions}, C{curves} et C{score_histograms}.
    """
    matched = _matched_or_404(dataset_id, iou_threshold)
    return {"n_acquisitions": len(matched.dataset.acquisitions),
            "curves": records(matched.curves),
            "score_histograms": records(matched.histograms)}


def _rings(geometry) -> list[list[list[float]]]:
    """Contours extérieurs d'un (Multi)Polygon, arrondis au cm.

    @param geometry: géométrie shapely en mètres.
    @return: une liste de points [x, y] par polygone non vide ; les autres types de géométrie
        (issus de la réparation d'un polygone invalide) sont ignorés.
    """
    parts = getattr(geometry, "geoms", [geometry])
    return [[[round(x, 2), round(y, 2)] for x, y in part.exterior.coords]
            for part in parts if part.geom_type == "Polygon" and not part.is_empty]


@app.get("/datasets/{dataset_id}/acquisitions/{acquisition_id}/detections")
def acquisition_detections(dataset_id: str, acquisition_id: str,
                           iou_threshold: float = Query(IOU_THRESHOLD, gt=0, le=1),
                           baseline_threshold: float = Query(CONFIDENCE_THRESHOLD, ge=0, le=1),
                           candidate_threshold: float = Query(CONFIDENCE_THRESHOLD, ge=0, le=1)) -> dict:
    """Objets et prédictions d'une acquisition, en mètres autour du centre du site, avec leur
    statut à ces seuils : objets found / missed, prédictions TP / FP / below (sous le seuil).
    \f
    @param dataset_id: identifiant du jeu, C{default} pour le jeu fourni.
    @param acquisition_id: identifiant de l'acquisition.
    @param iou_threshold: seuil d'IoU de l'appariement.
    @param baseline_threshold: seuil de confiance du baseline.
    @param candidate_threshold: seuil de confiance du candidate.
    @return: C{acquisition} (métadonnées), C{thresholds}, puis pour chaque modèle les listes
        C{ground_truth} et C{predictions}.
    @raise HTTPException: 404 si le jeu ou l'acquisition est inconnu.
    """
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
    """Paramètres d'une évaluation (corps JSON de POST /evaluations).
    \f
    @ivar dataset_id: identifiant du jeu à évaluer.
    @ivar iou_threshold: IoU minimale pour accepter un appariement.
    @ivar baseline_threshold: seuil de confiance du baseline.
    @ivar candidate_threshold: seuil de confiance du candidate.
    @ivar n_bootstrap: nombre de tirages du bootstrap.
    @ivar seed: graine du générateur aléatoire.
    """

    dataset_id: str = workspace.DEFAULT_ID
    iou_threshold: float = Field(IOU_THRESHOLD, gt=0, le=1)
    baseline_threshold: float = Field(CONFIDENCE_THRESHOLD, ge=0, le=1)
    candidate_threshold: float = Field(CONFIDENCE_THRESHOLD, ge=0, le=1)
    n_bootstrap: int = Field(N_BOOTSTRAP, ge=100, le=20_000)
    seed: int = SEED


def _evaluations_dir():
    """Dossier des évaluations lancées par l'API.

    @return: le sous-dossier evaluations/ de L{run_evaluation.default_results_dir}.
    """
    return default_results_dir() / "evaluations"


@app.post("/evaluations")
def create_evaluation(request: EvaluationRequest) -> dict:
    """Évaluation complète : métriques aux seuils choisis (un par modèle), différences avec
    intervalle à 95 % (bootstrap par site), sous-groupes, points de fonctionnement
    équivalents, table par acquisition, matrice de confusion, AP / mAP et calibration.
    Résultats écrits sur disque.
    \f
    @param request: paramètres de l'évaluation.
    @return: C{evaluation_id}, C{config} et les tables L{RESPONSE_TABLES}.
    @raise HTTPException: 404 si le jeu est inconnu, 422 si ses données ne sont pas conformes.
    """
    matched = _matched_or_404(request.dataset_id, request.iou_threshold)
    thresholds = {"baseline": request.baseline_threshold, "candidate": request.candidate_threshold}
    tables = evaluate(matched.predictions, matched.ground_truth, matched.dataset.acquisitions,
                      thresholds, request.n_bootstrap, request.seed, curves=matched.curves,
                      iou_threshold=request.iou_threshold)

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
    """Évaluations déjà lancées (contenu de leur config.json), de la plus récente à la plus ancienne.
    \f
    @return: une configuration par évaluation, liste vide s'il n'y en a aucune.
    """
    root = _evaluations_dir()
    if not root.is_dir():
        return []
    configs = [json.loads(p.read_text(encoding="utf-8")) for p in root.glob("*/config.json")]
    return sorted(configs, key=lambda c: c.get("date_utc", ""), reverse=True)


@app.get("/evaluations/{evaluation_id}/archive")
def evaluation_archive(evaluation_id: str) -> FileResponse:
    """Tous les CSV et le config.json d'une évaluation, en .zip.
    \f
    L'archive est créée à la première demande, puis réutilisée.

    @param evaluation_id: identifiant renvoyé par L{create_evaluation}.
    @return: le fichier .zip.
    @raise HTTPException: 404 si l'évaluation est inconnue.
    """
    folder = _evaluations_dir() / evaluation_id
    if not _EVALUATION_ID.match(evaluation_id) or not (folder / "config.json").is_file():
        raise HTTPException(404, f"Évaluation inconnue : {evaluation_id}")
    archive = folder.parent / f"{evaluation_id}.zip"
    if not archive.is_file():
        shutil.make_archive(str(archive.with_suffix("")), "zip", folder)
    return FileResponse(archive, media_type="application/zip", filename=archive.name)
