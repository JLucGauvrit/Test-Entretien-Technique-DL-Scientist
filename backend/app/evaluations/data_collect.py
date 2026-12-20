"""Chargement du jeu de test : métadonnées (CSV) + détections (GeoJSON).

Un jeu de données est un dossier organisé comme dans la consigne :

    acquisitions.csv
    ground_truth/<acquisition_id>.geojson
    baseline/<acquisition_id>.geojson
    candidate/<acquisition_id>.geojson

Le même code sert pour le dossier data/ fourni et pour une archive .zip
déposée par un utilisateur (elle est extraite, puis lue de la même façon).
"""

from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from shapely.geometry import shape

SOURCES = ("ground_truth", "baseline", "candidate")
CLASSES = ("vehicle-armored", "vehicle-military", "vehicle-launcher")
ACQUISITION_COLUMNS = (
    "acquisition_id", "site_id", "date", "satellite", "provider", "gsd_m",
    "off_nadir_deg", "snow_cover_pct", "cloud_haze_pct", "center_lon", "center_lat",
)
DETECTION_COLUMNS = ("acquisition_id", "source", "class", "score", "geometry")


def default_data_dir() -> Path:
    """DATA_DIR si défini (cas Docker : /data), sinon le dossier data/ du dépôt."""
    if "DATA_DIR" in os.environ:
        return Path(os.environ["DATA_DIR"])
    repo_root = Path(__file__).resolve().parents[3]  # backend/app/evaluations/ -> racine
    return repo_root / "data"


@dataclass
class Dataset:
    acquisitions: pd.DataFrame  # une ligne par acquisition (métadonnées)
    detections: pd.DataFrame    # une ligne par polygone, toutes sources confondues
    warnings: list[str] = field(default_factory=list)

    def detections_with_metadata(self) -> pd.DataFrame:
        """Détections enrichies du provider, gsd, neige... (pour découper les résultats)."""
        return self.detections.merge(self.acquisitions, on="acquisition_id", how="left")

    def summary(self) -> dict:
        counts = self.detections.groupby(["source", "class"]).size()
        return {
            "n_acquisitions": len(self.acquisitions),
            "n_sites": int(self.acquisitions["site_id"].nunique()),
            "n_objects": {
                source: {cls: int(counts.get((source, cls), 0)) for cls in CLASSES}
                for source in SOURCES
            },
            "warnings": self.warnings,
        }


def load_acquisitions(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype={"acquisition_id": str, "site_id": str})
    missing = set(ACQUISITION_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path.name} : colonnes manquantes {sorted(missing)}")
    if df["acquisition_id"].duplicated().any():
        raise ValueError(f"{csv_path.name} : acquisition_id en double")
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    return df


def load_geojson(path: Path) -> list[dict]:
    """Une entrée par polygone : class, score (None pour la vérité terrain), geometry."""
    with open(path, encoding="utf-8") as f:
        collection = json.load(f)
    if collection.get("type") != "FeatureCollection":
        raise ValueError(f"{path} : FeatureCollection attendue")

    rows = []
    for feature in collection["features"]:  # liste vide = acquisition sans objet, c'est valide
        props = feature.get("properties") or {}
        if props.get("class") not in CLASSES:
            raise ValueError(f"{path} : classe inconnue {props.get('class')!r}")
        geometry = shape(feature["geometry"])
        if geometry.geom_type != "Polygon":
            raise ValueError(f"{path} : Polygon attendu, reçu {geometry.geom_type}")
        rows.append({"class": props["class"], "score": props.get("score"), "geometry": geometry})
    return rows


def load_dataset(data_dir: Path | None = None) -> Dataset:
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    acquisitions = load_acquisitions(data_dir / "acquisitions.csv")
    expected_ids = set(acquisitions["acquisition_id"])
    warnings: list[str] = []

    rows = []
    for source in SOURCES:
        folder = data_dir / source
        found_ids = {p.stem for p in folder.glob("*.geojson")} if folder.is_dir() else set()

        # Fichier absent = on ne sait pas si l'acquisition est vide ou perdue : on refuse.
        missing = expected_ids - found_ids
        if missing:
            raise ValueError(f"{source}/ : {len(missing)} fichier(s) manquant(s), ex. {sorted(missing)[:3]}")
        extra = found_ids - expected_ids
        if extra:
            warnings.append(f"{source}/ : {len(extra)} fichier(s) absent(s) du CSV, ignoré(s)")

        for acquisition_id in sorted(expected_ids):
            for row in load_geojson(folder / f"{acquisition_id}.geojson"):
                rows.append({"acquisition_id": acquisition_id, "source": source, **row})

    detections = pd.DataFrame(rows, columns=list(DETECTION_COLUMNS))

    is_prediction = detections["source"] != "ground_truth"
    scores = detections.loc[is_prediction, "score"]
    if scores.isna().any() or not scores.between(0, 1).all():
        raise ValueError("Score manquant ou hors de [0, 1] dans les prédictions")

    n_invalid = int((~detections["geometry"].map(lambda g: g.is_valid)).sum())
    if n_invalid:
        warnings.append(f"{n_invalid} polygone(s) invalide(s) (auto-intersection)")

    return Dataset(acquisitions, detections, warnings)


def extract_zip(zip_path: Path, target_dir: Path) -> Path:
    """Extrait une archive déposée et renvoie le dossier qui contient acquisitions.csv."""
    target_dir = target_dir.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            # Protection "zip slip" : aucun fichier ne doit sortir du dossier cible
            if not (target_dir / member).resolve().is_relative_to(target_dir):
                raise ValueError(f"Chemin interdit dans l'archive : {member}")
        archive.extractall(target_dir)

    candidates = [p.parent for p in target_dir.rglob("acquisitions.csv") if "__MACOSX" not in p.parts]
    if len(candidates) != 1:
        raise ValueError("L'archive doit contenir exactement un acquisitions.csv")
    return candidates[0]
