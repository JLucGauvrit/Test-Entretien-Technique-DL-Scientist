"""Chargement du jeu de test : métadonnées (CSV) + détections (GeoJSON).

Un jeu de données est un dossier organisé comme dans la consigne::

    acquisitions.csv
    ground_truth/<acquisition_id>.geojson
    baseline/<acquisition_id>.geojson
    candidate/<acquisition_id>.geojson

Le même code sert pour le dossier data/ fourni et pour une archive .zip
déposée par un utilisateur (elle est extraite, puis lue de la même façon).

Le module valide les données au chargement : une anomalie qui fausserait les métriques
(fichier manquant, classe inconnue, score hors bornes) lève une erreur ; une anomalie
sans gravité est seulement signalée dans L{Dataset.warnings}.

@var SOURCES: les trois sous-dossiers attendus, qui servent aussi de valeurs à la colonne
    C{source} des tables.
@var CLASSES: les trois classes de véhicules acceptées.
@var ACQUISITION_COLUMNS: colonnes obligatoires de acquisitions.csv.
@var NUMERIC_COLUMNS: colonnes de acquisitions.csv qui doivent contenir des nombres.
@var FILLED_COLUMNS: colonnes de acquisitions.csv qui ne peuvent pas être vides, car le calcul
    en dépend : le site pour le bootstrap, le centre pour la projection en mètres, le
    fournisseur pour la matrice de confusion.
@var DETECTION_COLUMNS: colonnes de la table des détections construite par L{load_dataset}.
"""

from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from shapely.errors import ShapelyError
from shapely.geometry import Polygon, shape

SOURCES = ("ground_truth", "baseline", "candidate")
CLASSES = ("vehicle-armored", "vehicle-military", "vehicle-launcher")
ACQUISITION_COLUMNS = (
    "acquisition_id", "site_id", "date", "satellite", "provider", "gsd_m",
    "off_nadir_deg", "snow_cover_pct", "cloud_haze_pct", "center_lon", "center_lat",
)
NUMERIC_COLUMNS = (
    "gsd_m", "off_nadir_deg", "snow_cover_pct", "cloud_haze_pct", "center_lon", "center_lat",
)
FILLED_COLUMNS = ("acquisition_id", "site_id", "date", "provider", "center_lon", "center_lat")
DETECTION_COLUMNS = ("acquisition_id", "source", "class", "score", "geometry")


def default_data_dir() -> Path:
    """Donne le dossier de données à utiliser quand aucun n'est précisé.

    @return: C{DATA_DIR} si la variable d'environnement est définie (cas Docker : /data),
        sinon le dossier data/ du dépôt.
    """
    if "DATA_DIR" in os.environ:
        return Path(os.environ["DATA_DIR"])
    repo_root = Path(__file__).resolve().parents[3]  # backend/app/evaluations/ -> racine
    return repo_root / "data"


@dataclass
class Dataset:
    """Jeu de test chargé en mémoire, tel que renvoyé par L{load_dataset}.

    @ivar acquisitions: une ligne par acquisition (métadonnées de acquisitions.csv). Contient
        aussi les acquisitions sans aucun objet ni prédiction.
    @ivar detections: une ligne par polygone, toutes sources confondues, avec les colonnes
        L{DETECTION_COLUMNS}. Les géométries sont en degrés (WGS84, ordre lon/lat).
    @ivar warnings: anomalies non bloquantes rencontrées au chargement.
    """

    acquisitions: pd.DataFrame
    detections: pd.DataFrame
    warnings: list[str] = field(default_factory=list)

    def detections_with_metadata(self) -> pd.DataFrame:
        """Ajoute à chaque détection les métadonnées de son acquisition.

        Le site sert au bootstrap, le centre à la projection en mètres, et le reste (provider,
        gsd, neige...) à découper les résultats par sous-groupe.

        @return: une copie de C{detections} avec les colonnes de C{acquisitions} en plus.
        """
        return self.detections.merge(self.acquisitions, on="acquisition_id", how="left")

    def summary(self) -> dict:
        """Résume le contenu du jeu, pour l'interface et pour config.json.

        @return: dictionnaire sérialisable en JSON avec C{n_acquisitions}, C{n_sites}, C{n_objects}
            (nombre de polygones par source puis par classe) et C{warnings}.
        """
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
    """Lit et valide acquisitions.csv.

    @param csv_path: chemin du fichier CSV.
    @return: une ligne par acquisition, identifiants en texte et C{date} en datetime.
    @raise ValueError: colonne obligatoire absente, texte dans une colonne de
        L{NUMERIC_COLUMNS}, case vide dans une colonne de L{FILLED_COLUMNS}, date qui n'est pas
        au format AAAA-MM-JJ ou C{acquisition_id} en double.
    @raise OSError: fichier introuvable ou illisible.
    """
    df = pd.read_csv(csv_path, dtype={"acquisition_id": str, "site_id": str})
    missing = set(ACQUISITION_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path.name} : colonnes manquantes {sorted(missing)}")

    for column in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"{csv_path.name} : {column} doit contenir uniquement des nombres")

    # Une date illisible devient vide, puis elle est refusée avec les autres cases vides
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    for column in FILLED_COLUMNS:
        is_empty = df[column].isna()
        if is_empty.any():
            line = is_empty.idxmax() + 2  # +1 pour l'en-tête, +1 car l'index commence à 0
            raise ValueError(f"{csv_path.name} : {column} vide ou illisible, ligne {line}")

    if df["acquisition_id"].duplicated().any():
        raise ValueError(f"{csv_path.name} : acquisition_id en double")
    return df


def _read_polygon(geometry: dict | None, path: Path) -> Polygon:
    """Convertit la géométrie d'une feature GeoJSON en polygone shapely.

    @param geometry: contenu de la clé C{geometry}.
    @param path: fichier d'origine, pour le message d'erreur.
    @return: le polygone, en lon/lat.
    @raise ValueError: géométrie absente, illisible, vide ou autre que Polygon.
    """
    if geometry is None:
        raise ValueError(f"{path} : géométrie absente")
    try:
        polygon = shape(geometry)
    except (ShapelyError, ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        raise ValueError(f"{path} : géométrie illisible") from error
    if polygon.geom_type != "Polygon":
        raise ValueError(f"{path} : Polygon attendu, reçu {polygon.geom_type}")
    if polygon.is_empty:
        raise ValueError(f"{path} : géométrie vide")
    return polygon


def load_geojson(path: Path) -> list[dict]:
    """Lit et valide un fichier GeoJSON (une acquisition, une source).

    Une collection vide est valide : elle signifie « aucun objet » ou « aucune prédiction ».

    @param path: chemin du fichier .geojson.
    @return: une entrée par polygone, avec les clés C{class}, C{score} (None pour la vérité
        terrain) et C{geometry} (polygone shapely en lon/lat).
    @raise ValueError: JSON invalide, contenu autre qu'une FeatureCollection, classe inconnue ou
        géométrie refusée par L{_read_polygon}. Le message nomme le fichier.
    """
    # 1. Le fichier est un JSON lisible qui contient une liste de features
    try:
        with open(path, encoding="utf-8") as f:
            collection = json.load(f)
    except ValueError as error:  # JSON mal formé ou texte qui n'est pas en UTF-8
        raise ValueError(f"{path} : JSON illisible") from error
    if not isinstance(collection, dict) or collection.get("type") != "FeatureCollection":
        raise ValueError(f"{path} : FeatureCollection attendue")
    features = collection.get("features")
    if not isinstance(features, list) or not all(isinstance(f, dict) for f in features):
        raise ValueError(f"{path} : liste « features » absente ou mal formée")

    # 2. Chaque feature a une classe connue et un polygone
    rows = []
    for feature in features:  # liste vide = acquisition sans objet, c'est valide
        props = feature.get("properties")
        if not isinstance(props, dict):
            props = {}
        if props.get("class") not in CLASSES:
            raise ValueError(f"{path} : classe inconnue {props.get('class')!r}")
        geometry = _read_polygon(feature.get("geometry"), path)
        rows.append({"class": props["class"], "score": props.get("score"), "geometry": geometry})
    return rows


def _is_valid_score(score) -> bool:
    """Vérifie qu'un score est un nombre entre 0 et 1.

    @param score: valeur lue dans le GeoJSON, de n'importe quel type.
    @return: False aussi pour un score absent, un texte ou NaN.
    """
    is_number = isinstance(score, (int, float)) and not isinstance(score, bool)
    return is_number and 0 <= score <= 1


def load_dataset(data_dir: Path | None = None) -> Dataset:
    """Charge et valide un jeu de données complet.

    Un fichier présent sur le disque mais absent du CSV est ignoré avec un avertissement ;
    les polygones invalides sont gardés et signalés (ils sont réparés à la projection, voir
    L{evaluations.matching.to_meters}).

    @param data_dir: dossier du jeu ; None = L{default_data_dir}.
    @return: le jeu chargé.
    @raise ValueError: contenu non conforme, fichier GeoJSON manquant pour une acquisition,
        ou score absent ou hors de [0, 1] dans les prédictions.
    @raise OSError: acquisitions.csv introuvable.
    """
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    warnings: list[str] = []

    # 1. Le CSV donne la liste des acquisitions attendues
    acquisitions = load_acquisitions(data_dir / "acquisitions.csv")
    expected_ids = set(acquisitions["acquisition_id"])

    # 2. Pour chaque source, un fichier GeoJSON par acquisition attendue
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
            path = folder / f"{acquisition_id}.geojson"
            for row in load_geojson(path):
                # Une prédiction sans score valide fausserait les métriques : on refuse
                if source != "ground_truth" and not _is_valid_score(row["score"]):
                    raise ValueError(f"{path} : Score manquant ou hors de [0, 1] ({row['score']!r})")
                rows.append({"acquisition_id": acquisition_id, "source": source, **row})

    detections = pd.DataFrame(rows, columns=list(DETECTION_COLUMNS))

    # 3. Un polygone invalide sera réparé à la projection : on le signale seulement
    n_invalid = int((~detections["geometry"].map(lambda g: g.is_valid)).sum())
    if n_invalid:
        warnings.append(f"{n_invalid} polygone(s) invalide(s) (auto-intersection)")

    return Dataset(acquisitions, detections, warnings)


def extract_zip(zip_path: Path, target_dir: Path) -> Path:
    """Extrait une archive déposée et localise le jeu de données qu'elle contient.

    Les fichiers peuvent être à la racine de l'archive ou dans un sous-dossier. Les dossiers
    __MACOSX ajoutés par macOS sont ignorés.

    @param zip_path: archive .zip à extraire.
    @param target_dir: dossier de destination.
    @return: le dossier qui contient acquisitions.csv.
    @raise ValueError: archive illisible ou corrompue, chemin qui sort du dossier cible
        (attaque « zip slip »), ou archive qui ne contient pas exactement un acquisitions.csv.
    """
    target_dir = target_dir.resolve()
    try:
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.namelist():
                # Protection "zip slip" : aucun fichier ne doit sortir du dossier cible
                if not (target_dir / member).resolve().is_relative_to(target_dir):
                    raise ValueError(f"Chemin interdit dans l'archive : {member}")
            archive.extractall(target_dir)
    except zipfile.BadZipFile as error:  # n'hérite pas de ValueError
        raise ValueError("Archive .zip illisible ou corrompue") from error

    candidates = [p.parent for p in target_dir.rglob("acquisitions.csv") if "__MACOSX" not in p.parts]
    if len(candidates) != 1:
        raise ValueError("L'archive doit contenir exactement un acquisitions.csv")
    return candidates[0]
