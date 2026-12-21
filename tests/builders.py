"""Petits constructeurs de données de test, partagés par plusieurs fichiers de tests.

Les rectangles font environ 4 m x 4,4 m près de (5.0, 45.0), comme un véhicule.
"""

import json
from pathlib import Path

import pandas as pd

LON0, LAT0 = 5.0, 45.0
W, H = 0.00005, 0.00004  # taille d'un rectangle en degrés (~4 m x 4,4 m à 45° N)


def rect_coords(dx: float = 0.0, dy: float = 0.0, w: float = W, h: float = H) -> list:
    """Anneau fermé d'un rectangle lon/lat, décalé de (dx, dy) degrés du centre."""
    x0, y0 = LON0 + dx, LAT0 + dy
    return [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h], [x0, y0]]


def acquisition_row(acquisition_id: str, site_id: str = "S1", **overrides) -> dict:
    row = {
        "acquisition_id": acquisition_id, "site_id": site_id, "date": "2025-01-15",
        "satellite": "WV3", "provider": "MAXAR", "gsd_m": 0.3, "off_nadir_deg": 10.0,
        "snow_cover_pct": 0.0, "cloud_haze_pct": 0.0, "center_lon": LON0, "center_lat": LAT0,
    }
    row.update(overrides)
    return row


def feature(cls: str, coords: list | None = None, score: float | None = None,
            geometry: dict | None = None) -> dict:
    """Feature GeoJSON ; sans score pour la vérité terrain."""
    properties = {"class": cls}
    if score is not None:
        properties["score"] = score
    if geometry is None:
        geometry = {"type": "Polygon", "coordinates": [coords or rect_coords()]}
    return {"type": "Feature", "properties": properties, "geometry": geometry}


def write_geojson(path: Path, features: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}),
                    encoding="utf-8")
    return path


def matched_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tables (prédictions, vérité terrain) telles que les produit match_dataset, calculables à la main.

    Au seuil 0.5 :
      baseline  launcher : n_gt 4, found 2, tp 2, fp 1 -> rappel 0.50, précision 2/3
      candidate launcher : n_gt 4, found 3, tp 3, fp 1 -> rappel 0.75, précision 0.75
      baseline  armored  : n_gt 1, found 0, aucune prédiction -> rappel 0, précision NaN
      candidate armored  : n_gt 1, found 1, tp 1, fp 0 -> rappel 1, précision 1
      baseline  military : aucun objet, 1 FP -> rappel NaN, précision 0
    """
    L, A, M = "vehicle-launcher", "vehicle-armored", "vehicle-military"
    nan = float("nan")
    predictions = pd.DataFrame([
        ("baseline", L, 0.9, True), ("baseline", L, 0.6, True), ("baseline", L, 0.3, True),
        ("baseline", L, 0.7, False), ("baseline", L, 0.2, False),
        ("baseline", M, 0.8, False),
        ("candidate", L, 0.95, True), ("candidate", L, 0.8, True), ("candidate", L, 0.55, True),
        ("candidate", L, 0.4, True), ("candidate", L, 0.6, False),
        ("candidate", A, 0.7, True),
    ], columns=["source", "class", "score", "is_tp"])
    ground_truth = pd.DataFrame([
        ("baseline", L, 0.9), ("baseline", L, 0.6), ("baseline", L, 0.3), ("baseline", L, nan),
        ("baseline", A, nan),
        ("candidate", L, 0.95), ("candidate", L, 0.8), ("candidate", L, 0.55), ("candidate", L, 0.4),
        ("candidate", A, 0.7),
    ], columns=["source", "class", "matched_score"])
    return predictions, ground_truth


def site_tables(spec: list[tuple]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tables appariées par site, à partir de comptes.

    spec : (site_id, source, class, n_trouvés, n_manqués, n_faux_positifs).
    Toutes les prédictions ont le score 0.9 : au seuil 0.5, tp = found = n_trouvés.
    """
    preds, gts = [], []
    for site, source, cls, n_found, n_missed, n_fp in spec:
        base = {"site_id": site, "source": source, "class": cls}
        preds += [{**base, "score": 0.9, "is_tp": True}] * n_found
        preds += [{**base, "score": 0.9, "is_tp": False}] * n_fp
        gts += [{**base, "matched_score": 0.9}] * n_found
        gts += [{**base, "matched_score": float("nan")}] * n_missed
    return (pd.DataFrame(preds, columns=["site_id", "source", "class", "score", "is_tp"]),
            pd.DataFrame(gts, columns=["site_id", "source", "class", "matched_score"]))


def write_dataset(root: Path, acquisitions: list[dict],
                  features: dict[str, dict[str, list[dict]]] | None = None) -> Path:
    """Écrit un jeu de données complet : acquisitions.csv + un GeoJSON par source et acquisition.

    features[source][acquisition_id] = liste de features ; absent = FeatureCollection vide.
    """
    features = features or {}
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(acquisitions).to_csv(root / "acquisitions.csv", index=False)
    for source in ("ground_truth", "baseline", "candidate"):
        for row in acquisitions:
            acquisition_id = row["acquisition_id"]
            write_geojson(root / source / f"{acquisition_id}.geojson",
                          features.get(source, {}).get(acquisition_id, []))
    return root
