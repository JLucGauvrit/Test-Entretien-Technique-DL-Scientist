# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

A time-boxed (half a day) interview challenge for a Safran.AI Senior Deep Learning Scientist role: **should we ship the new version of a military vehicle detector?** The brief is `Challenge - Should we ship the new version of the detector (EN).pdf`; re-read it before making evaluation-design choices.

The task is to compare a `candidate` model against the production `baseline` on a fixed test set. There is no model training or inference here, only their prediction files.

Deliverables: the evaluation code (reusable by a team), a report of at most 2 pages or a commented notebook, and a 15-minute presentation in English. The author must justify every choice orally, and the brief prefers a clear approach with acknowledged limitations over exhaustive coverage.

## Constraints from the brief that drive the evaluation

- Satellite VHR imagery from MAXAR, AIRBUS and PLANET, about a hundred monitored sites, several acquisitions per site over about 18 months.
- Analysts validate or reject each detection. A missed vehicle is very likely never seen; a false alarm only costs analyst time.
- `vehicle-launcher` is the most important class for customers (the others are `vehicle-armored` and `vehicle-military`).
- Each delivered version runs with **a single confidence threshold** at the customer's site.
- The colleague's claim to check: at threshold 0.5, recall goes from 57% to 71%.
- The protocol must justify the matching between predictions and ground truth and the threshold(s) used, and the comparison must state how certain each difference is and why it might occur.

## Data

- `data/acquisitions.csv`: one row per acquisition (`acquisition_id`, `site_id`, `date`, `satellite`, `provider`, `gsd_m`, `off_nadir_deg`, `snow_cover_pct`, `cloud_haze_pct`, `center_lon`, `center_lat`).
- `data/{ground_truth,baseline,candidate}/<acquisition_id>.geojson`: one file per acquisition in each folder. Polygons are oriented rectangles with a `class` property; predictions also have a `score` in [0, 1].
- Coordinates are WGS84 (EPSG:4326, lon/lat order), so areas and distances in meters need a local projection.
- An empty FeatureCollection is valid (no vehicle or no prediction) and must still be counted.
- Acquisitions of the same site are not independent samples.

## Code layout

Front and back are separate services, each with its own `Dockerfile` and `requirements.txt` (versions pinned for repeatability).

- `backend/app/`: FastAPI (`main.py`, entry point `main:app`) and the evaluation package `evaluations/`, which depends on neither the API nor the UI. `run_evaluation.py` chains its modules and writes the results; `workspace.py` manages the available datasets and the matching cache.
- `frontend/app/`: Gradio UI (`main.py` layout, `api.py` HTTP client, `charts.py`, `views.py`), calls the backend through `API_URL`.
- `tests/`: unit tests of the backend, run with `python -m pytest tests` from the repository root.
- `rapport.pdf`: the 2-page report (in French).
- `data/` is mounted read-only at `/data` in the backend (`DATA_DIR`), `results/` at `/results` (`RESULTS_DIR`).

Run with `docker compose up --build --watch` (Gradio on http://localhost:7860, API on http://localhost:8000/docs).
