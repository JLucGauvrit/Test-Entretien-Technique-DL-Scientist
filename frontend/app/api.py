"""Client HTTP du backend : toute donnée affichée par l'interface vient de l'API."""

import os
import tempfile
from pathlib import Path

import gradio as gr
import requests

API_URL = os.environ.get("API_URL", "http://localhost:8000")
# Le premier appel sur un (jeu, IoU) déclenche l'appariement (~45 s sur le jeu fourni).
TIMEOUT_S = 600


def call(method: str, path: str, **kwargs):
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=TIMEOUT_S, **kwargs)
    except requests.RequestException as error:
        raise gr.Error(f"Backend injoignable ({API_URL}) : {error}") from error
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise gr.Error(f"API {response.status_code} : {detail}")
    return response


def get(path: str, **params):
    return call("GET", path, params=params).json()


def healthy() -> bool:
    try:
        return requests.get(f"{API_URL}/health", timeout=3).ok
    except requests.RequestException:
        return False


def datasets() -> list[dict]:
    return get("/datasets")


def summary(dataset_id: str) -> dict:
    return get(f"/datasets/{dataset_id}/summary")


def acquisitions(dataset_id: str) -> list[dict]:
    return get(f"/datasets/{dataset_id}/acquisitions")


def upload(zip_path: str) -> dict:
    with open(zip_path, "rb") as f:
        return call("POST", "/datasets",
                    files={"file": (Path(zip_path).name, f, "application/zip")}).json()


def delete_dataset(dataset_id: str) -> None:
    call("DELETE", f"/datasets/{dataset_id}")


def curves(dataset_id: str, iou_threshold: float) -> dict:
    return get(f"/datasets/{dataset_id}/curves", iou_threshold=iou_threshold)


def detections(dataset_id: str, acquisition_id: str, iou_threshold: float,
               baseline_threshold: float, candidate_threshold: float) -> dict:
    return get(f"/datasets/{dataset_id}/acquisitions/{acquisition_id}/detections",
               iou_threshold=iou_threshold, baseline_threshold=baseline_threshold,
               candidate_threshold=candidate_threshold)


def evaluate(**request) -> dict:
    return call("POST", "/evaluations", json=request).json()


def evaluations() -> list[dict]:
    return get("/evaluations")


def archive(evaluation_id: str) -> str:
    """Télécharge l'archive .zip d'une évaluation dans un fichier temporaire et renvoie son chemin."""
    content = call("GET", f"/evaluations/{evaluation_id}/archive").content
    path = Path(tempfile.gettempdir()) / "detector-eval" / f"{evaluation_id}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return str(path)
