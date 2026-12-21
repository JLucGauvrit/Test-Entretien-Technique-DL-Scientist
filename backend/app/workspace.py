"""Jeux de données disponibles pour l'API et cache des calculs lents.

- Le jeu "default" est le dossier data/ (DATA_DIR) ; les jeux déposés en .zip sont
  extraits dans UPLOAD_DIR/<dataset_id>/ (identifiant hexadécimal de 8 caractères).
- L'appariement prend ~45 s sur le jeu fourni : il est calculé une fois par
  (jeu, seuil d'IoU) et gardé en mémoire, avec les courbes par seuil qui en dépendent.
  Deux requêtes simultanées sur la même clé attendent le même calcul.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
import uuid
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Callable

import pandas as pd

from evaluations.data_collect import Dataset, default_data_dir, extract_zip, load_dataset
from evaluations.matching import match_dataset
from evaluations.operating_points import score_histograms, threshold_curves

UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", Path(tempfile.gettempdir()) / "uploads"))
DEFAULT_ID = "default"
_UPLOAD_ID = re.compile(r"^[0-9a-f]{8}$")
MAX_CACHED = 6  # entrées gardées par cache (les plus anciennes sont oubliées)


class UnknownDataset(KeyError):
    pass


def dataset_dir(dataset_id: str) -> Path:
    """Dossier d'un jeu de données ; refuse tout identifiant qui n'est pas connu."""
    if dataset_id == DEFAULT_ID:
        return default_data_dir()
    if not _UPLOAD_ID.match(dataset_id):  # aussi une protection contre ../ dans l'URL
        raise UnknownDataset(dataset_id)
    root = UPLOAD_DIR / dataset_id / "data"
    found = [p.parent for p in root.rglob("acquisitions.csv") if "__MACOSX" not in p.parts]
    if len(found) != 1:
        raise UnknownDataset(dataset_id)
    return found[0]


def save_upload(file: BinaryIO, filename: str) -> tuple[str, dict]:
    """Enregistre et valide une archive .zip ; renvoie (dataset_id, résumé). Lève ValueError."""
    dataset_id = uuid.uuid4().hex[:8]
    folder = UPLOAD_DIR / dataset_id
    folder.mkdir(parents=True)
    zip_path = folder / "upload.zip"
    with open(zip_path, "wb") as f:
        shutil.copyfileobj(file, f)
    try:
        data_dir = extract_zip(zip_path, folder / "data")
        summary = load_dataset(data_dir).summary()
    except (ValueError, OSError):
        shutil.rmtree(folder, ignore_errors=True)
        raise
    zip_path.unlink()
    meta = {"name": filename, "uploaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return dataset_id, summary


def list_datasets() -> list[dict]:
    """Le jeu fourni puis les jeux déposés, du plus récent au plus ancien."""
    datasets = [{"dataset_id": DEFAULT_ID, "name": "Jeu de test fourni (data/)", "uploaded_utc": None}]
    uploads = []
    if UPLOAD_DIR.is_dir():
        for folder in UPLOAD_DIR.iterdir():
            meta_path = folder / "meta.json"
            if _UPLOAD_ID.match(folder.name) and meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                uploads.append({"dataset_id": folder.name, **meta})
    uploads.sort(key=lambda d: d.get("uploaded_utc") or "", reverse=True)
    for d in datasets + uploads:
        d["matched_iou"] = sorted(iou for (ds, iou) in _ready_keys() if ds == d["dataset_id"])
    return datasets + uploads


# --- cache ------------------------------------------------------------------------------

_lock = threading.Lock()
_cache: dict[tuple, Future] = {}


def _memoize(key: tuple, compute: Callable):
    """Calcule compute() une seule fois par clé, même si plusieurs requêtes arrivent ensemble."""
    with _lock:
        future = _cache.get(key)
        owner = future is None
        if owner:
            future = _cache[key] = Future()
            same_kind = [k for k in _cache if k[0] == key[0]]
            for old in same_kind[:-MAX_CACHED]:
                _cache.pop(old, None)
    if owner:
        try:
            future.set_result(compute())
        except BaseException as error:
            future.set_exception(error)
            with _lock:
                _cache.pop(key, None)  # une erreur n'est pas mise en cache
    return future.result()


def _ready_keys() -> list[tuple[str, float]]:
    with _lock:
        return [(k[1], k[2]) for k, f in _cache.items()
                if k[0] == "matched" and f.done() and f.exception() is None]


def get_dataset(dataset_id: str) -> Dataset:
    data_dir = dataset_dir(dataset_id)
    return _memoize(("dataset", dataset_id), lambda: load_dataset(data_dir))


@dataclass
class Matched:
    dataset: Dataset
    predictions: pd.DataFrame       # une ligne par prédiction (iou, is_tp), géométries en mètres
    ground_truth: pd.DataFrame      # une ligne par objet et par modèle (matched_score)
    curves: pd.DataFrame            # métriques par seuil (threshold_curves)
    histograms: pd.DataFrame        # histogrammes des scores TP / FP


def get_matched(dataset_id: str, iou_threshold: float) -> Matched:
    iou_threshold = round(float(iou_threshold), 2)
    dataset = get_dataset(dataset_id)

    def compute() -> Matched:
        predictions, ground_truth = match_dataset(dataset, iou_threshold)
        return Matched(dataset, predictions, ground_truth,
                       threshold_curves(predictions, ground_truth), score_histograms(predictions))

    return _memoize(("matched", dataset_id, iou_threshold), compute)
