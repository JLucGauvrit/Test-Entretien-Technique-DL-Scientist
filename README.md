# Detector Eval : faut-il livrer la nouvelle version du détecteur ?

[![CI/CD](https://github.com/JLucGauvrit/Test-Entretien-Technique-DL-Scientist/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/JLucGauvrit/Test-Entretien-Technique-DL-Scientist/actions/workflows/ci-cd.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Gradio](https://img.shields.io/badge/UI-Gradio-F97316)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)
![Registry](https://img.shields.io/badge/images-GHCR-181717?logo=github)

Cet outil compare un nouveau détecteur de véhicules militaires (`candidate`) à celui en
production (`baseline`) sur des images satellite à très haute résolution de MAXAR, AIRBUS et
PLANET. Il travaille uniquement à partir de leurs fichiers de prédictions, sans entraînement ni
inférence.

Projet réalisé pour le challenge technique *Senior Deep Learning Scientist* de Safran.AI
(brief : `Challenge - Should we ship the new version of the detector (EN).pdf`).

**Instance en ligne :** https://safran-test.gvrt.fr/

## La question

Un collègue affirme qu'au seuil de confiance 0,5, le rappel passe de 57 % à 71 %. Est-ce
suffisant pour livrer ? Le contexte d'utilisation fixe les règles de la comparaison :

- **Un véhicule manqué coûte plus cher qu'une fausse alerte.** Les analystes valident ou
  rejettent chaque détection : un véhicule manqué a très peu de chances d'être vu, alors qu'une
  fausse alerte ne coûte que du temps d'analyse.
- **La classe prioritaire est `vehicle-launcher`** ; les deux autres sont `vehicle-armored` et
  `vehicle-military`.
- **Chaque version livrée fonctionne chez le client avec un seul seuil de confiance**, commun à
  toutes les classes.
- **Les acquisitions d'un même site ne sont pas indépendantes** : le calcul d'incertitude doit en
  tenir compte.

## La réponse

**Ne pas livrer le candidate en l'état.** L'analyse complète est dans [`rapport.pdf`](rapport.pdf)
(2 pages).

- **Le gain annoncé ne vaut que pour les blindés.** Toutes classes confondues, le rappel passe de
  54,2 % à 66,2 % au seuil de 0,5, avec 76 % de fausses alertes en plus.
- **À nombre de fausses alertes égal, le gain disparaît** : le candidate perd 2,8 points de rappel,
  et 8,8 points sur les lanceurs.
- **La régression vient des lanceurs PLANET**, dont le rappel chute de 52,4 % à 24,2 % à charge
  égale.

## Démarrage rapide

Prérequis : Docker avec le plugin Compose.

```bash
docker compose up -d
```

- Interface : http://localhost:7860
- API (Swagger) : http://localhost:8000/docs

Au démarrage, l'API prépare le jeu fourni pendant environ 45 secondes. Le premier affichage peut
donc attendre la fin de ce calcul.

### En développement

```bash
docker compose up --build --watch
```

`--build` reconstruit les images et `--watch` suit les fichiers : les modifications de
`backend/app` et `frontend/app` sont synchronisées à chaud, et un changement de
`requirements.txt` déclenche une reconstruction.

Dans le backend, `data/` est monté en lecture seule sur `/data` (`DATA_DIR`) et `results/`
sur `/results` (`RESULTS_DIR`).

## Les scripts d'évaluation

Le dossier [`backend/app/evaluations/`](backend/app/evaluations/) contient toute la méthode. Il ne
dépend ni de l'API ni de l'interface, et peut donc servir à comparer d'autres versions du
détecteur. Chaque script répond à une question :

```
 fichiers CSV et GeoJSON
          │
   1. data_collect        lire et vérifier les données
          │
   2. matching            associer chaque prédiction à un véhicule réel
          │
          ├── 3. metrics              combien de véhicules trouvés, combien d'erreurs ?
          │        ├── 4. operating_points   à quel seuil comparer les modèles ?
          │        └── 5. uncertainty        la différence est-elle sûre ?
          ├── 6. matrice_confusion    quelles classes sont confondues ?
          ├── 7. average_precision    que vaut le modèle, tous seuils confondus ?
          └── 8. calibration          peut-on croire le score annoncé ?
```

[`run_evaluation.py`](backend/app/run_evaluation.py), un dossier plus haut, enchaîne ces étapes et
écrit les résultats.

### 1. [`data_collect.py`](backend/app/evaluations/data_collect.py) : les données sont-elles utilisables ?

Lit `acquisitions.csv` et un fichier GeoJSON par image pour la vérité terrain, le `baseline` et le
`candidate`. Une image sans véhicule ni prédiction est valide et reste comptée. En revanche, un
fichier manquant, une classe inconnue ou un score hors de [0, 1] arrête le chargement : mieux vaut
une erreur qu'un résultat faux.

### 2. [`matching.py`](backend/app/evaluations/matching.py) : cette prédiction correspond-elle à un véhicule réel ?

Une prédiction est correcte si elle recouvre un véhicule de la même image et de la même classe avec
une IoU (surface commune divisée par surface totale) d'au moins 0,5. Les prédictions sont traitées
du score le plus haut au plus bas, et chaque véhicule ne peut être associé qu'une fois : une
deuxième détection du même véhicule est une fausse alerte.

L'appariement est fait une seule fois, sans seuil de confiance. Tous les seuils peuvent ensuite être
testés sans le refaire.

### 3. [`metrics.py`](backend/app/evaluations/metrics.py) : que trouve et que rate chaque modèle ?

Applique un seuil de confiance, puis compte les détections correctes (TP), les fausses alertes (FP)
et les véhicules manqués (FN). Il en déduit trois mesures :

- **rappel** : part des véhicules réels qui sont trouvés ;
- **précision** : part des alertes qui sont correctes ;
- **F1** : bilan des deux, avec le même poids pour chacun.

Le rappel d'un groupe sans véhicule n'est pas défini : il est laissé vide plutôt que mis à 0, car il
n'y avait rien à trouver.

### 4. [`operating_points.py`](backend/app/evaluations/operating_points.py) : à quel seuil comparer les deux modèles ?

Les scores des deux modèles ne sont pas à la même échelle, donc les comparer au même seuil peut
tromper. Le `baseline` garde son seuil, et le script cherche celui du `candidate` qui donne autant
de fausses alertes, la même précision ou le même rappel. À charge de travail égale pour les
analystes, la question devient simple : trouve-t-on plus de véhicules ?

### 5. [`uncertainty.py`](backend/app/evaluations/uncertainty.py) : la différence est-elle réelle ou due au hasard ?

Calcule un intervalle de confiance à 95 % par bootstrap : 2 000 jeux de test sont simulés en tirant
des sites au hasard, avec remise, et la différence est mesurée sur chacun.

- Le tirage porte sur des **sites entiers**, car les images d'un même site se ressemblent.
- Les deux modèles sont évalués sur **les mêmes sites tirés**, ce qui mesure directement
  l'incertitude de leur différence.
- La graine est fixe : la même entrée donne toujours le même résultat.

### 6. [`matrice_confusion.py`](backend/app/evaluations/matrice_confusion.py) : le véhicule est-il vu, mais mal classé ?

Reprend les véhicules manqués et les fausses alertes, puis les associe entre eux sans regarder la
classe. On distingue ainsi un lanceur que le modèle n'a pas vu d'un lanceur annoncé comme
`vehicle-military`. Dans le second cas, l'analyste reçoit quand même une alerte à cet endroit.

### 7. [`average_precision.py`](backend/app/evaluations/average_precision.py) : que vaut le modèle sans choisir de seuil ?

Calcule l'AP de chaque classe, c'est-à-dire l'aire sous la courbe précision-rappel, et leur moyenne,
le mAP. L'AP ne dépend que de l'ordre des scores, pas de leur valeur : elle compare donc équitablement
deux modèles dont les scores ne sont pas à la même échelle. Elle complète la comparaison à un seuil
donné sans la remplacer, puisque le client n'utilise qu'un seul seuil.

### 8. [`calibration.py`](backend/app/evaluations/calibration.py) : peut-on croire le score annoncé ?

Range les prédictions par tranche de score et calcule la part de détections correctes dans chacune.
Un modèle bien calibré a raison environ 55 % du temps quand il annonce 0,55. C'est ce script qui
montre pourquoi le seuil 0,5 n'a pas le même effet sur les deux modèles.

### Lancer l'évaluation sans Docker

Avec Python 3.12, depuis la racine du dépôt :

```bash
pip install -r backend/requirements.txt
cd backend/app
python run_evaluation.py
```

Les résultats sont écrits dans `results/` : un fichier CSV par table, et `config.json` qui garde les
paramètres pour refaire la même évaluation. Pour changer les données ou les seuils, depuis
`backend/app` :

```python
from run_evaluation import run_evaluation

run_evaluation(
    data_dir="chemin/vers/un/jeu",       # même organisation que data/
    results_dir="chemin/vers/resultats",
    confidence_threshold={"baseline": 0.5, "candidate": 0.71},
)
```

### Tests

Chaque script a ses tests, sur de petits exemples calculables à la main. Depuis la racine du dépôt :

```bash
pip install -r tests/requirements.txt
python -m pytest tests
```

## Architecture

```
┌────────────────┐   HTTP (API_URL)   ┌──────────────────────┐
│ Gradio  :7860  │ ─────────────────> │ FastAPI  :8000       │
│ frontend/      │                    │ backend/app/         │
└────────────────┘                    │  └─ evaluations/     │
                                      └─────────┬────────────┘
                                   /data (ro) ──┤── /results
```

| Chemin | Rôle |
|---|---|
| `backend/app/evaluations/` | Méthode d'évaluation (voir [Les scripts d'évaluation](#les-scripts-dévaluation)) |
| `backend/app/run_evaluation.py` | Enchaîne les scripts et écrit les résultats |
| `backend/app/main.py` | API FastAPI |
| `backend/app/workspace.py` | Jeux de données disponibles (fourni et déposés) et cache de l'appariement |
| `frontend/app/` | Interface Gradio (`main.py` mise en page, `api.py` client HTTP, `charts.py` graphiques, `views.py` textes et tableaux) |
| `data/` | `acquisitions.csv` + `ground_truth/`, `baseline/`, `candidate/` (un GeoJSON par acquisition) |
| `results/` | Sorties des évaluations (`results/evaluations/<id>/` pour celles lancées depuis l'API) |
| `tests/` | Tests unitaires |
| `rapport.pdf` | Rapport d'analyse et recommandation (2 pages) |
| `deploy/` | Déploiement sur la VM (voir [deploy/README.md](deploy/README.md)) |

### Interface

| Onglet | Contenu |
|---|---|
| Synthèse | Rappel, précision, fausses alertes par image avec IC 95 % ; matrice de confusion des deux modèles, filtrable par fournisseur |
| Seuil de confiance | Courbes rappel / fausses alertes selon le seuil, précision-rappel, distribution des scores TP / FP ; AP par classe, mAP et F1 ; seuils du candidate qui égalent le baseline (charge, précision, rappel), applicables en un clic |
| Calibration | Part de détections correctes selon le score annoncé, par modèle et par classe |
| Sous-groupes | Différences par fournisseur, satellite, GSD, angle, neige, nuages, avec IC 95 % |
| Images | Images où les modèles divergent le plus ; vue vérité terrain / prédictions côte à côte |
| Données | Résumé du jeu, métadonnées, dépôt d'un nouveau jeu `.zip` |
| Méthode & export | Protocole et limites, téléchargement des résultats, historique |

## Documentation du code

Les docstrings du backend sont converties en site HTML par [pydoctor](https://pydoctor.readthedocs.io)
(configuration : `pydoctor.ini`). L'interface sert cette documentation sur `/doc/`
(http://localhost:7860/doc/), toujours à la version déployée. Pour la générer soi-même, depuis la
racine du dépôt :

```bash
pip install -r backend/requirements-docs.txt
pydoctor
```

Ouvrir ensuite `docs/api/index.html` (dossier généré, non versionné).

## CI/CD

Workflow : [`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml)

| Étape | Déclencheur | Contenu |
|---|---|---|
| **unit-tests** | PR vers `main`, push sur `main`, manuel | Tests unitaires `pytest` dans l'image Python du backend |
| **test** | après `unit-tests` | `docker compose build` + `up`, smoke tests sur `/health`, `/datasets/default/summary`, l'UI et `/doc/` ; logs en cas d'échec |
| **publish** | `main` uniquement (hors PR), après `test` | Build et push des images `detector-eval-backend` et `detector-eval-frontend` sur GHCR, taguées par SHA de commit |
| **deploy** | VM, timer systemd (2 min) | Récupère les images du SHA validé, retombe sur la version précédente en cas d'échec |

Aucun port entrant ni secret côté VM : elle tire les images, GitHub ne s'y connecte pas.
Détails et exploitation : [deploy/README.md](deploy/README.md).
