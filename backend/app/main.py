import os
import shutil
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile

from evaluations.data_collect import extract_zip, load_dataset

app = FastAPI(title="Detector evaluation API")

UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", Path(tempfile.gettempdir()) / "uploads"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/datasets/default/summary")
def default_dataset_summary() -> dict:
    return load_dataset().summary()


@app.post("/datasets")
def upload_dataset(file: UploadFile) -> dict:
    """Reçoit un .zip au format de data/, le valide et renvoie son identifiant et son résumé."""
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(400, "Envoyer une archive .zip au même format que data/")

    dataset_id = uuid.uuid4().hex[:8]
    dataset_dir = UPLOAD_DIR / dataset_id
    dataset_dir.mkdir(parents=True)
    zip_path = dataset_dir / "upload.zip"
    with open(zip_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        data_dir = extract_zip(zip_path, dataset_dir / "data")
        summary = load_dataset(data_dir).summary()
    except (ValueError, OSError) as error:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise HTTPException(422, str(error)) from error
    return {"dataset_id": dataset_id, **summary}
