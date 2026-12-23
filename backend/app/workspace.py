"""Jeux de données disponibles pour l'API et cache des calculs lents.

    - Le jeu "default" est le dossier data/ (DATA_DIR) ; les jeux déposés en .zip sont
      extraits dans UPLOAD_DIR/<dataset_id>/ (identifiant hexadécimal de 8 caractères).
    - L'appariement prend ~45 s sur le jeu fourni : il est calculé une fois par
      (jeu, seuil d'IoU) et gardé en mémoire, avec les courbes par seuil qui en dépendent.
      Deux requêtes simultanées sur la même clé attendent le même calcul.

Le cache est propre au processus : il est perdu au redémarrage de l'API.

@var UPLOAD_DIR: dossier des jeux déposés (variable d'environnement UPLOAD_DIR, sinon le
    dossier temporaire du système).
@var DEFAULT_ID: identifiant du jeu fourni.
@var _UPLOAD_ID: forme obligatoire de l'identifiant d'un jeu déposé.
@var MAX_CACHED: entrées gardées par type de cache (les plus anciennes sont oubliées).
@var _lock: verrou qui protège L{_cache}.
@var _cache: résultats terminés ou en cours. La clé commence par le type d'entrée :
    C{("dataset", id)} ou C{("matched", id, iou)}.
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
    """Identifiant de jeu de données inconnu ou mal formé (réponse 404 dans l'API)."""


def dataset_dir(dataset_id: str) -> Path:
    """Dossier d'un jeu de données ; refuse tout identifiant qui n'est pas connu.

    @param dataset_id: L{DEFAULT_ID} ou identifiant renvoyé par L{save_upload}.
    @return: dossier qui contient acquisitions.csv.
    @raise UnknownDataset: identifiant mal formé ou jeu introuvable.
    """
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
    """Enregistre une archive .zip, l'extrait et la valide.

    Si le contenu est refusé (ValueError ou OSError), le dossier créé est supprimé.

    @param file: contenu binaire de l'archive.
    @param filename: nom d'origine, gardé dans meta.json pour l'affichage.
    @return: C{(dataset_id, résumé)}, résumé au format de
        L{evaluations.data_collect.Dataset.summary}.
    @raise ValueError: archive illisible ou données non conformes.
    @raise OSError: fichier attendu absent, ou erreur d'écriture.
    """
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
    """Liste le jeu fourni puis les jeux déposés, du plus récent au plus ancien.

    @return: un dictionnaire par jeu : C{dataset_id}, C{name}, C{uploaded_utc} (None pour le jeu
        fourni) et C{matched_iou}, seuils d'IoU dont l'appariement est déjà en cache.
    """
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


def delete_dataset(dataset_id: str) -> None:
    """Supprime un jeu déposé : son dossier et les résultats qui en dépendent dans le cache.

    Les évaluations déjà écrites dans RESULTS_DIR sont gardées.

    @param dataset_id: identifiant renvoyé par L{save_upload}.
    @raise PermissionError: le jeu fourni (L{DEFAULT_ID}) ne peut pas être supprimé.
    @raise UnknownDataset: identifiant mal formé ou jeu introuvable.
    @raise OSError: le dossier n'a pas pu être supprimé.
    """
    if dataset_id == DEFAULT_ID:
        raise PermissionError("Le jeu de test fourni ne peut pas être supprimé")
    folder = UPLOAD_DIR / dataset_id
    if not _UPLOAD_ID.match(dataset_id) or not folder.is_dir():
        raise UnknownDataset(dataset_id)
    shutil.rmtree(folder)
    with _lock:
        for key in [k for k in _cache if k[1] == dataset_id]:
            _cache.pop(key)


# --- cache ------------------------------------------------------------------------------

_lock = threading.Lock()
_cache: dict[tuple, Future] = {}


def _memoize(key: tuple, compute: Callable):
    """Calcule C{compute()} une seule fois par clé, même si plusieurs requêtes arrivent ensemble.

    Le premier appelant (« owner ») dépose un Future dans le cache et fait le calcul ; les
    suivants trouvent ce Future et attendent son résultat. Le calcul se fait hors du verrou,
    donc les autres clés ne sont pas bloquées.

    @param key: clé du cache, dont le premier élément est le type d'entrée.
    @param compute: fonction sans argument qui produit la valeur.
    @return: la valeur calculée ou déjà en cache.
    @raise BaseException: toute erreur de C{compute}, transmise à tous ceux qui attendent. Elle
        n'est pas gardée en cache : l'appel suivant recommence le calcul.
    """
    with _lock:
        future = _cache.get(key)
        owner = future is None
        if owner:
            future = _cache[key] = Future()
            # dict garde l'ordre d'insertion : les premières clés sont les plus anciennes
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
    """Appariements terminés sans erreur et encore en cache.

    @return: liste de C{(dataset_id, iou_threshold)}.
    """
    with _lock:
        return [(k[1], k[2]) for k, f in _cache.items()
                if k[0] == "matched" and f.done() and f.exception() is None]


def get_dataset(dataset_id: str) -> Dataset:
    """Charge un jeu de données, ou le reprend du cache.

    @param dataset_id: identifiant du jeu.
    @return: le jeu chargé et validé.
    @raise UnknownDataset: identifiant inconnu.
    @raise ValueError: données non conformes.
    @raise OSError: fichier introuvable.
    """
    data_dir = dataset_dir(dataset_id)
    return _memoize(("dataset", dataset_id), lambda: load_dataset(data_dir))


@dataclass
class Matched:
    """Résultat de l'appariement d'un jeu à un seuil d'IoU, gardé en cache.

    Contient tout ce qui ne dépend pas du seuil de confiance choisi par l'utilisateur.

    @ivar dataset: jeu de données d'origine.
    @ivar predictions: une ligne par prédiction (C{iou}, C{is_tp}), géométries en mètres.
    @ivar ground_truth: une ligne par objet et par modèle (C{matched_score}).
    @ivar curves: métriques par seuil, voir L{evaluations.operating_points.threshold_curves}.
    @ivar histograms: histogrammes des scores TP / FP, voir
        L{evaluations.operating_points.score_histograms}.
    """

    dataset: Dataset
    predictions: pd.DataFrame       # une ligne par prédiction (iou, is_tp), géométries en mètres
    ground_truth: pd.DataFrame      # une ligne par objet et par modèle (matched_score)
    curves: pd.DataFrame            # métriques par seuil (threshold_curves)
    histograms: pd.DataFrame        # histogrammes des scores TP / FP


def get_matched(dataset_id: str, iou_threshold: float) -> Matched:
    """Apparie un jeu de données à un seuil d'IoU, ou reprend le résultat du cache.

    @param dataset_id: identifiant du jeu.
    @param iou_threshold: seuil d'IoU, arrondi à 0,01 pour limiter le nombre d'entrées en cache.
    @return: tables appariées, courbes et histogrammes.
    @raise UnknownDataset: identifiant inconnu.
    @raise ValueError: données non conformes.
    @raise OSError: fichier introuvable.
    """
    iou_threshold = round(float(iou_threshold), 2)
    dataset = get_dataset(dataset_id)

    def compute() -> Matched:
        """Calcul complet, exécuté seulement si la clé n'est pas en cache."""
        predictions, ground_truth = match_dataset(dataset, iou_threshold)
        return Matched(dataset, predictions, ground_truth,
                       threshold_curves(predictions, ground_truth), score_histograms(predictions))

    return _memoize(("matched", dataset_id, iou_threshold), compute)
