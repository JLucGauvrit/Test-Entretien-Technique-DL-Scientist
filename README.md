# Detector Eval — faut-il livrer la nouvelle version du détecteur ?

[![CI/CD](https://github.com/JLucGauvrit/Test-Entretien-Technique-DL-Scientist/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/JLucGauvrit/Test-Entretien-Technique-DL-Scientist/actions/workflows/ci-cd.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Gradio](https://img.shields.io/badge/UI-Gradio-F97316)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)
![Registry](https://img.shields.io/badge/images-GHCR-181717?logo=github)

| | |
|---|---|
| **Python** | 3.12 (image `python:3.12-slim`, dépendances figées dans `requirements.txt`) |
| **CI/CD** | GitHub Actions : build + smoke test → publication GHCR → déploiement VM |

Outil d'évaluation comparant un modèle `candidate` au `baseline` de production pour la
détection de véhicules militaires en imagerie satellite THR (MAXAR, AIRBUS, PLANET), à
partir de leurs seuls fichiers de prédictions. Réalisé pour le challenge technique
*Senior Deep Learning Scientist* de Safran.AI (brief : `Challenge - Should we ship the new version of the detector (EN).pdf`).

## Contexte et contraintes

- Classes : `vehicle-launcher` (prioritaire pour les clients), `vehicle-armored`, `vehicle-military`.
- Les analystes valident ou rejettent chaque détection : un véhicule manqué n'est jamais vu, une fausse alerte ne coûte que du temps d'analyse.
- Une version livrée tourne avec **un seul seuil de confiance** chez le client.
- Affirmation à vérifier : à seuil 0,5, le rappel passe de 57 % à 71 %.
- Les acquisitions d'un même site ne sont pas indépendantes (à prendre en compte dans l'incertitude).

## Architecture

```
┌────────────────┐   HTTP (API_URL)   ┌──────────────────────┐
│ Gradio  :7860  │ ─────────────────▶ │ FastAPI  :8000       │
│ frontend/      │                    │ backend/app/         │
└────────────────┘                    │  └─ evaluations/     │
                                      └─────────┬────────────┘
                                   /data (ro) ──┤── /results
```

| Chemin | Rôle |
|---|---|
| `backend/app/main.py` | API FastAPI (routes ci-dessous) |
| `backend/app/workspace.py` | Jeux de données disponibles (fourni + déposés) et cache de l'appariement par (jeu, IoU) |
| `backend/app/run_evaluation.py` | `evaluate()` : toutes les tables de résultats à partir des tables appariées ; utilisable aussi en CLI |
| `backend/app/evaluations/` | Package d'évaluation réutilisable : chargement (`data_collect.py`), appariement (`matching.py`), métriques (`metrics.py`), bootstrap par site (`uncertainty.py`), seuils équivalents (`operating_points.py`) |
| `frontend/app/` | Interface Gradio (`main.py` mise en page, `api.py` client HTTP, `charts.py` graphiques, `views.py` textes et tableaux) |
| `data/` | `acquisitions.csv` + `ground_truth/`, `baseline/`, `candidate/` (un GeoJSON par acquisition) |
| `results/` | Sorties des évaluations (`results/evaluations/<id>/` pour celles lancées depuis l'API) |
| `deploy/` | Déploiement sur la VM (voir [deploy/README.md](deploy/README.md)) |

### API

L'interface n'accède à rien d'autre que l'API : tout ce qu'elle montre est aussi disponible par HTTP.

| Route | Rôle |
|---|---|
| `GET /health` | Santé |
| `GET /datasets` · `POST /datasets` | Jeux disponibles · dépôt d'un `.zip` au format de `data/` (validé) |
| `GET /datasets/{id}/summary` · `/acquisitions` | Résumé (images, sites, objets) · métadonnées ; `id = default` pour `data/` |
| `GET /datasets/{id}/curves?iou_threshold=` | Rappel, précision, TP, FP par seuil de confiance (pas de 0,01) et histogrammes de scores |
| `GET /datasets/{id}/acquisitions/{acq}/detections` | Polygones d'une image (en mètres) avec leur statut TP / FP / manqué aux seuils donnés |
| `POST /evaluations` | Évaluation complète : un seuil **par modèle**, IC 95 % par bootstrap de sites, sous-groupes, seuils équivalents, table par image ; écrite sur disque |
| `GET /evaluations` · `GET /evaluations/{id}/archive` | Historique · archive `.zip` des CSV et du `config.json` |

L'appariement prend ~45 s sur le jeu fourni : il est pré-calculé au démarrage de l'API (IoU 0,5) puis gardé en mémoire ; une évaluation prend ensuite quelques secondes.

### Interface

| Onglet | Contenu |
|---|---|
| Synthèse | Rappel, précision, fausses alertes par image avec IC 95 % ; lecture guidée (vérification de l'affirmation 57 % → 71 %, comparaison à charge analyste égale, sous-groupes défavorables) |
| Seuil de confiance | Courbes rappel / fausses alertes selon le seuil, précision-rappel, distribution des scores TP / FP ; seuils du candidate qui égalent le baseline (charge, précision, rappel), applicables en un clic |
| Sous-groupes | Différences par fournisseur, satellite, GSD, angle, neige, nuages, avec IC 95 % |
| Images | Images où les modèles divergent le plus ; vue vérité terrain / prédictions côte à côte |
| Données | Résumé du jeu, métadonnées, dépôt d'un nouveau jeu `.zip` |
| Méthode & export | Protocole et limites, téléchargement des résultats, historique |

Les coordonnées sont en WGS84 (EPSG:4326) : toute surface ou distance en mètres passe par une projection locale. Un `FeatureCollection` vide est valide et reste compté.

## Démarrage rapide

Prérequis : Docker avec le plugin compose.

```bash
docker compose up --build --watch
```

- Interface : http://localhost:7860
- API (Swagger) : http://localhost:8000/docs

`data/` est monté en lecture seule sur `/data` (`DATA_DIR`), `results/` sur `/results` (`RESULTS_DIR`).
Avec `--watch`, les modifications de `backend/app` et `frontend/app` sont synchronisées à chaud ; un changement de `requirements.txt` déclenche un rebuild.

## Documentation du code

Les docstrings du backend sont au format Epytext (`@param`, `@return`, `@raise`, `L{lien}`) et
converties en site HTML par [pydoctor](https://pydoctor.readthedocs.io) (configuration : `pydoctor.ini`).
Depuis la racine du dépôt :

```bash
pip install -r backend/requirements-docs.txt
pydoctor
```

Ouvrir ensuite `docs/api/index.html` (dossier généré, non versionné). La documentation est aussi
générée au build de l'image du frontend et servie par l'interface sur `/doc/`
(http://localhost:7860/doc/), donc toujours à la version déployée. Dans les routes FastAPI,
`\f` sépare le texte affiché dans Swagger des champs réservés à cette documentation.

## CI/CD

Workflow : [`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml)

| Étape | Déclencheur | Contenu |
|---|---|---|
| **test** | PR vers `main`, push sur `main`, manuel | `docker compose build` + `up`, smoke tests sur `/health`, `/datasets/default/summary`, l'UI et `/doc/` ; logs en cas d'échec |
| **publish** | push sur `main` uniquement, après `test` | Build et push des images `detector-eval-backend` et `detector-eval-frontend` sur GHCR, taguées par SHA de commit |
| **deploy** | VM, timer systemd (2 min) | Récupère les images du SHA validé, retombe sur la version précédente en cas d'échec |

Aucun port entrant ni secret côté VM : elle tire les images, GitHub ne s'y connecte pas.
Détails et exploitation : [deploy/README.md](deploy/README.md).

## Limites assumées

Le brief privilégie une approche claire aux limites explicites plutôt que l'exhaustivité. Les choix d'appariement (seuil d'IoU, projection), de seuil de confiance et de quantification d'incertitude (regroupement par site) sont justifiés dans le rapport / la présentation.

## Licence

Projet d'évaluation technique, non destiné à la redistribution.
