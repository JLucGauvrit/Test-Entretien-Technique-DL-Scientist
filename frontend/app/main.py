"""Interface Gradio : évaluer le candidate contre le baseline, tout en passant par l'API.

Flux : la barre latérale fixe le jeu de données et les seuils ; « Évaluer » appelle
POST /evaluations (+ les courbes par seuil) et garde la réponse dans un gr.State. Chaque
onglet se redessine depuis cet état, sans nouveau calcul, quand on change un filtre.
Les curseurs de seuil mettent aussi à jour en direct les courbes et la vue image.
"""

import os
from pathlib import Path

import gradio as gr
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

import api
import charts
import views

DEFAULT_IOU, DEFAULT_THRESHOLD, DEFAULT_BOOTSTRAP, DEFAULT_SEED = 0.5, 0.5, 2000, 42

METHOD_MD = """
### Protocole

**Appariement prédictions ↔ vérité terrain.** Par image et par classe, les prédictions sont
prises par score décroissant ; chacune prend l'objet encore libre avec lequel son IoU est la
plus forte, si cette IoU atteint le seuil (0,5 par défaut). Un objet n'est apparié qu'une
fois : un doublon est une fausse alerte. Une prédiction de la mauvaise classe compte comme
une fausse alerte **et** un véhicule manqué. Les polygones sont projetés en mètres autour du
centre du site avant le calcul, pour des surfaces lisibles et un affichage fidèle ; l'IoU serait
la même en degrés.

**Métriques.** Le **rappel** passe en premier : un véhicule non détecté ne sera très
probablement jamais vu. La **précision** et les **fausses alertes par image** mesurent le coût
pour les analystes, qui revoient chaque détection. Les lanceurs, prioritaires pour les
clients, sont toujours présentés à part.

**F1, AP et mAP.** Le **F1** résume précision et rappel en un chiffre, à un seuil donné. L'**AP**
est l'aire sous la courbe précision-rappel d'une classe, tous seuils confondus ; le **mAP** est
la moyenne des AP des trois classes. L'AP ne dépend que de l'ordre des scores : elle ne
récompense pas un modèle qui augmente simplement tous ses scores.

**Calibration.** Les prédictions sont rangées par tranche de score de 0,1 ; dans chaque tranche,
on compare le score moyen à la part de détections correctes, TP / (TP + FP).

**Matrice de confusion.** Les TP forment la diagonale. Les véhicules manqués et les fausses
alertes sont ensuite appariés entre eux sans regarder la classe, au même seuil d'IoU : chaque
paire est un véhicule bien localisé mais mal classé. Le reste va dans le « fond ». Les totaux
sont donc exactement les TP / FP / FN des autres tableaux.

**Seuil de confiance.** Chaque version livrée tourne avec un seul seuil chez le client, mais
pas forcément le même d'une version à l'autre : les scores de deux modèles ne sont pas
calibrés entre eux. Comparer au même seuil 0,5 mélange un vrai gain et un décalage des
scores. On compare donc aussi le candidate réglé pour donner **la même charge analyste**,
la même précision ou le même rappel que le baseline à son seuil de production
(onglet *Seuil de confiance*, puis relancer l'évaluation à ce seuil pour avoir l'intervalle).

**Incertitude.** Les images d'un même site ne sont pas indépendantes : on rééchantillonne
des **sites entiers** (bootstrap, 2000 tirages, graine fixe), et les deux modèles sur les
mêmes tirages (bootstrap apparié). On obtient l'intervalle à 95 % de la *différence*
candidate − baseline et la part des tirages où le candidate est meilleur.

### Limites assumées
- Un seul jeu de test ; les sous-groupes multiplient les comparaisons (environ une sur 20
  sortira « significative » par hasard) et certains comptent peu de sites.
- IoU 0,5 sur des objets de quelques pixels : tester un seuil plus bas avec le curseur IoU
  pour voir si les conclusions tiennent avec une localisation plus tolérante.
- Appariement glouton (standard COCO / VOC) et non optimal (hongrois).
- Pas d'étude de la dérive temporelle (18 mois d'acquisitions).
- AP, mAP, F1 et calibration sont donnés sans intervalle de confiance : un petit écart n'est
  pas établi.
"""

CSS = """
.hero h1 { margin: 0 0 4px 0; font-size: 1.6rem; }
.hero p { margin: 0; color: var(--body-text-color-subdued); }
.api-pill { display:inline-block; padding:2px 10px; border-radius:999px; font-size:.8rem;
            border:1px solid var(--border-color-primary); margin-left:8px; }
.config-line { font-size:.9rem; color: var(--body-text-color-subdued); margin-bottom:12px; }
.kpi-grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap:12px; }
.kpi-grid.small { grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); margin-bottom:12px; }
.kpi { border:1px solid var(--border-color-primary); border-radius:12px; padding:14px 16px;
       background: var(--block-background-fill); }
.kpi-title { font-size:.8rem; text-transform:uppercase; letter-spacing:.04em;
             color: var(--body-text-color-subdued); margin-bottom:6px; }
.kpi-values { font-size:1.35rem; font-weight:600; font-variant-numeric: tabular-nums; }
.kpi-values .arrow { margin:0 6px; color: var(--body-text-color-subdued); font-weight:400; }
.kpi-delta { margin:6px 0; font-size:1.05rem; font-weight:600; font-variant-numeric: tabular-nums; }
.kpi-delta .ci { display:block; font-size:.8rem; font-weight:400; color: var(--body-text-color-subdued); }
.kpi-note { margin-top:8px; font-size:.78rem; color: var(--body-text-color-subdued); }
.dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; }
.dot.baseline { background:#257de0; } .dot.candidate { background:#f47230; }
.badge { display:inline-block; padding:2px 10px; border-radius:999px; font-size:.8rem; font-weight:600; }
.badge.good { background:rgba(10,172,35,.14); color:#006c10; }
.badge.bad { background:rgba(220,60,61,.14); color:#b42324; }
.badge.neutral { background:rgba(128,128,128,.16); color: var(--body-text-color-subdued); }
.dark .badge.good { color:#53c556; } .dark .badge.bad { color:#eb6263; }
table.counts { width:100%; border-collapse:collapse; font-variant-numeric: tabular-nums; }
table.counts th, table.counts td { padding:6px 10px; border-bottom:1px solid var(--border-color-primary); text-align:right; }
table.counts th:first-child, table.counts td:first-child { text-align:left; }
.warn { margin-top:10px; padding:8px 14px; border-radius:8px; background:rgba(242,166,0,.12); }
.nice-table { --font-mono: var(--font); }
.nice-table table, .nice-table table * { font-family: var(--font) !important;
                                         font-variant-numeric: tabular-nums; font-size:.86rem; }
"""


# --- données de la barre latérale ---------------------------------------------------------

def dataset_choices() -> list[tuple[str, str]]:
    return [(f"{d['name']}" + (f" · {d['dataset_id']}" if d["dataset_id"] != "default" else ""),
             d["dataset_id"]) for d in api.datasets()]


def api_status() -> str:
    ok = api.healthy()
    return (f"<span class='api-pill'>{'🟢 API connectée' if ok else '🔴 API injoignable'}")


def on_load():
    choices = dataset_choices()
    return api_status(), gr.update(choices=choices, value="default")


def show_dataset(dataset_id: str):
    if not dataset_id:
        return "", pd.DataFrame()
    summary = api.summary(dataset_id)
    acquisitions = pd.DataFrame(api.acquisitions(dataset_id))
    if "date" in acquisitions:
        acquisitions["date"] = acquisitions["date"].astype(str).str[:10]
    return views.dataset_html(summary, dataset_id), acquisitions


def upload_dataset(zip_path: str | None):
    if zip_path is None:
        raise gr.Error("Dépose d'abord une archive .zip")
    result = api.upload(zip_path)
    gr.Info(f"Jeu {result['dataset_id']} chargé : {result['n_acquisitions']} images, "
            f"{result['n_sites']} sites. Lance l'évaluation depuis la barre latérale.")
    return gr.update(choices=dataset_choices(), value=result["dataset_id"])


def delete_controls(dataset_id: str | None):
    """Affiche le bouton de suppression pour un jeu déposé et referme la confirmation."""
    deletable = bool(dataset_id) and dataset_id != "default"
    return gr.update(visible=deletable), gr.update(visible=False)


def ask_delete(dataset_id: str):
    message = (f"**Supprimer définitivement le jeu `{dataset_id}` ?** Ses fichiers sont effacés ; "
               "les évaluations déjà lancées sont gardées.")
    return gr.update(visible=False), gr.update(visible=True), message


def delete_dataset(dataset_id: str):
    api.delete_dataset(dataset_id)
    gr.Info(f"Jeu {dataset_id} supprimé.")
    return gr.update(choices=dataset_choices(), value="default"), None


# --- évaluation ------------------------------------------------------------------------------

def start_message():
    return ("⏳ **Évaluation en cours…** La première sur un couple (jeu, IoU) lance "
            "l'appariement : environ 45 s sur le jeu fourni, ensuite quelques secondes.")


def run_evaluation(dataset_id, iou, tb, tc, n_bootstrap, seed):
    if not dataset_id:
        raise gr.Error("Choisir un jeu de données")
    evaluation = api.evaluate(dataset_id=dataset_id, iou_threshold=iou, baseline_threshold=tb,
                              candidate_threshold=tc, n_bootstrap=int(n_bootstrap), seed=int(seed))
    curves = api.curves(dataset_id, iou)
    return evaluation, curves, status_message(evaluation, dataset_id, iou, tb, tc)


def status_message(ev, dataset_id, iou, tb, tc) -> str:
    if not ev:
        return "Aucune évaluation pour l'instant."
    c = ev["config"]
    current = (c["dataset_id"], round(c["iou_threshold"], 2), round(c["confidence_threshold"]["baseline"], 2),
               round(c["confidence_threshold"]["candidate"], 2))
    if current != (dataset_id, round(iou, 2), round(tb, 2), round(tc, 2)):
        return ("⚠️ **Paramètres modifiés** : les courbes et la vue image suivent déjà les curseurs, "
                "mais la synthèse et les intervalles datent de l'évaluation précédente. "
                "Cliquer sur **Évaluer** pour les mettre à jour.")
    return f"✅ Évaluation **{ev['evaluation_id']}** à jour."


def _curves_df(cv) -> pd.DataFrame:
    return pd.DataFrame(cv["curves"])


def render_summary(ev):
    if not ev:
        return "", charts.empty(), pd.DataFrame()
    rows = views.class_rows(ev)
    return (views.summary_html(ev),
            charts.forest_figure(rows, title="Différence candidate − baseline par classe (IC 95 %)"),
            views.class_table(ev))


def render_confusion(ev, provider):
    """Redessine la matrice de confusion pour un fournisseur, ou pour toutes les images (« Tous »).

    Ne relance aucun calcul : la table de l'évaluation contient déjà le détail par fournisseur.
    """
    if not ev:
        return charts.empty()
    table = pd.DataFrame(ev["confusion_matrix"])
    if provider != "Tous":
        table = table[table["provider"] == provider]
    return charts.confusion_figure(table, views.CONFUSION_LABELS)


def render_thresholds(ev, cv, cls, tb, tc):
    if not ev or not cv:
        return charts.empty(), charts.empty(), charts.empty(), pd.DataFrame(), pd.DataFrame(), ""
    thresholds = {"baseline": tb, "candidate": tc}
    curves = _curves_df(cv)
    n_acq = cv["n_acquisitions"]
    note = (f"Seuils du candidate qui égalent le baseline réglé à "
            f"**{ev['config']['confidence_threshold']['baseline']:.2f}** (seuil de l'évaluation), "
            f"pour : **{views.CLASS_LABELS[cls]}**. Un bouton règle le candidate sur ce seuil et relance "
            "l'évaluation, pour obtenir l'intervalle de confiance à ce point de fonctionnement.")
    return (charts.threshold_figure(curves, cls, thresholds, n_acq),
            charts.pr_figure(curves, cls, thresholds),
            charts.histogram_figure(pd.DataFrame(cv["score_histograms"]), cls, thresholds),
            views.quality_table(ev, curves, thresholds), views.operating_table(ev, cls, n_acq), note)


def render_calibration(ev, cls):
    """Redessine la courbe de calibration et son tableau pour une classe, sans nouveau calcul."""
    if not ev:
        return charts.empty(), pd.DataFrame()
    return charts.calibration_figure(pd.DataFrame(ev["calibration"]), cls), views.calibration_table(ev, cls)


def render_slices(ev, cls, metric):
    if not ev:
        return charts.empty(), pd.DataFrame()
    rows = views.slice_rows(ev, cls, metric)
    title = f"{views.METRIC_LABELS[metric]} · {views.CLASS_LABELS[cls]} : candidate − baseline par sous-groupe"
    return charts.forest_figure(rows, title=title), views.slice_table(rows)


def _acquisitions(ev, sort, provider) -> tuple[pd.DataFrame, str | None]:
    table = views.acquisition_table(ev, sort, provider)
    return table, (table["Acquisition"].iloc[0] if len(table) else None)


def render_acquisitions(ev, sort, provider):
    if not ev:
        return pd.DataFrame(), gr.update(choices=[])
    table, first = _acquisitions(ev, sort, provider)
    return table, gr.update(choices=list(table["Acquisition"]), value=first)


def render_viewer(ev, acquisition_id, tb, tc):
    if not ev or not acquisition_id:
        return charts.empty("Choisir une image", 620), ""
    c = ev["config"]
    detections = api.detections(c["dataset_id"], acquisition_id, c["iou_threshold"], tb, tc)
    return charts.acquisition_figure(detections), views.acquisition_caption(detections)


def render_export(ev):
    history = pd.DataFrame([
        {"Évaluation": e.get("evaluation_id"), "Date (UTC)": e.get("date_utc"), "Jeu": e.get("dataset_id"),
         "IoU": e.get("iou_threshold"),
         "Seuil baseline": (e.get("confidence_threshold") or {}).get("baseline"),
         "Seuil candidate": (e.get("confidence_threshold") or {}).get("candidate"),
         "Bootstrap": e.get("n_bootstrap"), "Graine": e.get("seed")}
        for e in api.evaluations()])
    if not ev:
        return "", None, history
    info = (f"Évaluation **{ev['evaluation_id']}** — archive avec un CSV par table (métriques, "
            "courbes, bootstrap, sous-groupes, points de fonctionnement, tables appariées) et "
            "`config.json` pour la refaire à l'identique.")
    return info, api.archive(ev["evaluation_id"]), history


def render_all(ev, cv, cls_t, tb, tc, cls_s, metric_s, sort, provider, confusion_prov, cls_c):
    """Redessine tous les onglets après une évaluation.

    Les paramètres suivent l'ordre de view_inputs, les valeurs renvoyées celui de view_outputs.
    """
    acq_table, first = _acquisitions(ev, sort, provider)
    return (*render_summary(ev), *render_thresholds(ev, cv, cls_t, tb, tc),
            *render_slices(ev, cls_s, metric_s),
            acq_table, gr.update(choices=list(acq_table["Acquisition"]), value=first),
            *render_viewer(ev, first, tb, tc), *render_export(ev),
            render_confusion(ev, confusion_prov), *render_calibration(ev, cls_c))


def pick_threshold(criterion):
    def pick(ev, cls, current):
        threshold = views.operating_threshold(ev, cls, criterion) if ev else None
        if threshold is None:
            gr.Warning("Aucun seuil du candidate ne satisfait ce critère pour cette classe.")
            return current
        return threshold
    return pick


# Documentation générée par pydoctor : /doc dans l'image Docker, docs/api du dépôt en local.
DOCS_DIR = Path(os.environ.get("DOCS_DIR", Path(__file__).parent / "../../docs/api"))

# Routes de l'API Gradio : description des fonctions et appels directs. L'interface ne s'en sert
# pas, elle passe par /gradio_api/queue/, qui doit rester ouvert.
CLOSED_ROUTES = ("/config", "/gradio_api/info", "/gradio_api/openapi.json",
                 "/gradio_api/run", "/gradio_api/api", "/gradio_api/call")


def closed_route():
    raise HTTPException(404)


# --- mise en page ----------------------------------------------------------------------------

with gr.Blocks(title="Detector evaluation · baseline vs candidate", fill_width=True) as demo:
    evaluation_state = gr.State(None)
    curves_state = gr.State(None)

    with gr.Sidebar(open=True, width=330):
        gr.Markdown("### Paramètres de l'évaluation")
        dataset = gr.Dropdown(label="Jeu de données", choices=[], value=None, interactive=True)
        iou = gr.Slider(0.1, 0.9, value=DEFAULT_IOU, step=0.05, label="Seuil d'IoU (appariement)",
                        info="Recouvrement minimal pour qu'une prédiction compte comme trouvée")
        baseline_t = gr.Slider(0.01, 0.99, value=DEFAULT_THRESHOLD, step=0.01,
                               label="🔵 Seuil de confiance baseline")
        candidate_t = gr.Slider(0.01, 0.99, value=DEFAULT_THRESHOLD, step=0.01,
                                label="🟠 Seuil de confiance candidate",
                                info="Un seuil par version livrée : ils peuvent différer")
        with gr.Accordion("Incertitude (bootstrap par site)", open=False):
            n_bootstrap = gr.Number(DEFAULT_BOOTSTRAP, label="Tirages", precision=0, minimum=100, maximum=20000)
            seed = gr.Number(DEFAULT_SEED, label="Graine", precision=0)
        with gr.Row():
            run_button = gr.Button("Évaluer", variant="primary", scale=2)
            reset_button = gr.Button("0,5 / 0,5", scale=1)
        status = gr.Markdown("Aucune évaluation pour l'instant.")

    with gr.Row(elem_classes="hero"):
        gr.HTML("<h1>Faut-il livrer le candidate&nbsp;?</h1>"
                "<p>Détecteur de véhicules militaires sur imagerie satellite THR : comparaison "
                "indépendante du candidate et du baseline de production sur le jeu de test."
                + (" <a href='/doc/' target='_blank'>Documentation du code</a>" if DOCS_DIR.is_dir() else "")
                + "</p>")
        api_pill = gr.HTML()

    with gr.Tabs():
        with gr.Tab("Synthèse"):
            summary_html = gr.HTML()
            class_plot = gr.Plot(show_label=False)
            class_df = gr.Dataframe(label="Détail par classe", interactive=False, wrap=True, elem_classes="nice-table")
            gr.Markdown("#### Matrice de confusion\n"
                        "Une ligne par vraie classe, une colonne par classe prédite. Colonne **Fond** : "
                        "véhicules sans détection. Ligne **Fond** : fausses alertes sans véhicule manqué en face.")
            confusion_provider = gr.Radio(["Tous", "MAXAR", "AIRBUS", "PLANET"], value="Tous", label="Fournisseur")
            confusion_plot = gr.Plot(show_label=False)

        with gr.Tab("Seuil de confiance"):
            threshold_class = gr.Radio([(views.CLASS_LABELS[c], c) for c in views.CLASSES], value="all",
                                       label="Classe", info="Les points suivent les curseurs de seuil en direct")
            threshold_plot = gr.Plot(show_label=False)
            with gr.Row():
                pr_plot = gr.Plot(show_label=False)
                histogram_plot = gr.Plot(show_label=False)
            gr.Markdown("#### AP et F1 par classe\n"
                        "**AP** : aire sous la courbe précision-rappel, sans choisir de seuil ; le **mAP** est la "
                        "moyenne des trois classes. **F1** : précision et rappel en un chiffre, au seuil des "
                        "curseurs, puis au meilleur seuil de chaque modèle.")
            quality_df = gr.Dataframe(interactive=False, wrap=True, elem_classes="nice-table")
            gr.Markdown("#### Points de fonctionnement équivalents")
            operating_note = gr.Markdown()
            operating_df = gr.Dataframe(interactive=False, wrap=True, elem_classes="nice-table")
            with gr.Row():
                same_fp_button = gr.Button("Candidate à même charge analyste", variant="secondary")
                same_precision_button = gr.Button("Candidate à même précision")
                same_recall_button = gr.Button("Candidate à même rappel")

        with gr.Tab("Calibration"):
            gr.Markdown("Le score annoncé dit-il vrai ? Sur la diagonale, oui. **En dessous**, le modèle est "
                        "trop confiant ; **au-dessus**, il est trop prudent. Toutes les prédictions sont "
                        "utilisées : les curseurs de confiance ne changent rien ici.")
            calibration_class = gr.Radio([(views.CLASS_LABELS[c], c) for c in views.CLASSES], value="all",
                                         label="Classe")
            calibration_plot = gr.Plot(show_label=False)
            calibration_df = gr.Dataframe(label="Détections correctes par tranche de score",
                                          interactive=False, wrap=True, elem_classes="nice-table")

        with gr.Tab("Sous-groupes"):
            gr.Markdown("Où les modèles diffèrent : par fournisseur, satellite et conditions "
                        "d'acquisition. Intervalle à 95 % par bootstrap des sites du groupe ; "
                        "un groupe de peu de sites donne un intervalle large.")
            with gr.Row():
                slice_class = gr.Radio([(views.CLASS_LABELS[c], c) for c in views.CLASSES],
                                       value="vehicle-launcher", label="Classe")
                slice_metric = gr.Radio([("Rappel", "recall"), ("Précision", "precision")],
                                        value="recall", label="Métrique")
            slice_plot = gr.Plot(show_label=False)
            slice_df = gr.Dataframe(interactive=False, wrap=True, elem_classes="nice-table")

        with gr.Tab("Images"):
            gr.Markdown("Les images où les deux modèles divergent le plus, pour comprendre *pourquoi*. "
                        "Cliquer une ligne pour l'afficher.")
            with gr.Row():
                acquisition_sort = gr.Dropdown(list(views.ACQUISITION_SORTS), label="Trier par",
                                               value=next(iter(views.ACQUISITION_SORTS)))
                acquisition_provider = gr.Dropdown(["Tous", "MAXAR", "AIRBUS", "PLANET"], value="Tous",
                                                   label="Fournisseur")
                acquisition_id = gr.Dropdown(label="Image affichée", choices=[], interactive=True)
            acquisition_df = gr.Dataframe(interactive=False, max_height=320, elem_classes="nice-table")
            acquisition_caption = gr.Markdown()
            acquisition_plot = gr.Plot(show_label=False)

        with gr.Tab("Données"):
            dataset_info = gr.HTML()
            delete_button = gr.Button("🗑️ Supprimer ce jeu de données", variant="stop", visible=False)
            with gr.Column(visible=False) as delete_confirm:
                delete_message = gr.Markdown()
                with gr.Row():
                    delete_yes = gr.Button("Confirmer la suppression", variant="stop")
                    delete_no = gr.Button("Annuler")
            with gr.Accordion("Déposer un nouveau jeu de données (.zip)", open=False):
                gr.Markdown("Même organisation que `data/` : `acquisitions.csv` et les dossiers "
                            "`ground_truth/`, `baseline/`, `candidate/` avec un `<acquisition_id>.geojson` "
                            "par acquisition. L'archive est validée par l'API avant d'être acceptée.")
                zip_input = gr.File(label="Archive .zip", file_types=[".zip"])
            acquisitions_df = gr.Dataframe(label="Acquisitions (acquisitions.csv)", interactive=False, elem_classes="nice-table",
                                           max_height=400)

        with gr.Tab("Méthode & export"):
            with gr.Row():
                with gr.Column(scale=3):
                    gr.Markdown(METHOD_MD)
                with gr.Column(scale=2):
                    gr.Markdown("### Export")
                    export_info = gr.Markdown()
                    download = gr.DownloadButton("Télécharger les résultats (.zip)", value=None)
            history_df = gr.Dataframe(label="Évaluations précédentes (RESULTS_DIR/evaluations)",
                                      interactive=False, elem_classes="nice-table")

    # --- câblage -------------------------------------------------------------------------------
    params = [dataset, iou, baseline_t, candidate_t, n_bootstrap, seed]
    view_inputs = [evaluation_state, curves_state, threshold_class, baseline_t, candidate_t,
                   slice_class, slice_metric, acquisition_sort, acquisition_provider, confusion_provider,
                   calibration_class]
    threshold_outputs = [threshold_plot, pr_plot, histogram_plot, quality_df, operating_df, operating_note]
    view_outputs = [summary_html, class_plot, class_df, *threshold_outputs,
                    slice_plot, slice_df, acquisition_df, acquisition_id,
                    acquisition_plot, acquisition_caption, export_info, download, history_df,
                    confusion_plot, calibration_plot, calibration_df]

    def evaluate_after(event):
        """Enchaîne : message d'attente -> POST /evaluations -> redessin de tous les onglets."""
        return (event.then(start_message, outputs=status)
                .then(run_evaluation, inputs=params, outputs=[evaluation_state, curves_state, status])
                .success(render_all, inputs=view_inputs, outputs=view_outputs))

    load = demo.load(on_load, outputs=[api_pill, dataset])
    load.then(show_dataset, inputs=dataset, outputs=[dataset_info, acquisitions_df])
    evaluate_after(load)

    evaluate_after(run_button.click(lambda: None))
    evaluate_after(reset_button.click(lambda: (DEFAULT_THRESHOLD, DEFAULT_THRESHOLD),
                                      outputs=[baseline_t, candidate_t]))
    for button, criterion in ((same_fp_button, "same_fp"), (same_precision_button, "same_precision"),
                              (same_recall_button, "same_recall")):
        evaluate_after(button.click(pick_threshold(criterion),
                                    inputs=[evaluation_state, threshold_class, candidate_t],
                                    outputs=candidate_t))

    dataset.input(show_dataset, inputs=dataset, outputs=[dataset_info, acquisitions_df])
    zip_input.upload(upload_dataset, inputs=zip_input, outputs=dataset).success(
        show_dataset, inputs=dataset, outputs=[dataset_info, acquisitions_df])

    # Suppression d'un jeu déposé, en deux clics ; on revient ensuite au jeu fourni.
    dataset.change(delete_controls, inputs=dataset, outputs=[delete_button, delete_confirm])
    delete_button.click(ask_delete, inputs=dataset,
                        outputs=[delete_button, delete_confirm, delete_message])
    delete_no.click(delete_controls, inputs=dataset, outputs=[delete_button, delete_confirm])
    deleted = delete_yes.click(delete_dataset, inputs=dataset, outputs=[dataset, zip_input])
    evaluate_after(deleted.success(show_dataset, inputs=dataset,
                                   outputs=[dataset_info, acquisitions_df]))

    # Curseurs : courbes et vue image en direct, et signal si la synthèse n'est plus à jour.
    for slider in (baseline_t, candidate_t):
        slider.release(render_thresholds,
                       inputs=[evaluation_state, curves_state, threshold_class, baseline_t, candidate_t],
                       outputs=threshold_outputs) \
              .then(render_viewer, inputs=[evaluation_state, acquisition_id, baseline_t, candidate_t],
                    outputs=[acquisition_plot, acquisition_caption])
    for control in (dataset, iou, baseline_t, candidate_t):
        control.change(status_message, inputs=[evaluation_state, dataset, iou, baseline_t, candidate_t],
                       outputs=status)

    threshold_class.change(render_thresholds,
                           inputs=[evaluation_state, curves_state, threshold_class, baseline_t, candidate_t],
                           outputs=threshold_outputs)
    calibration_class.change(render_calibration, inputs=[evaluation_state, calibration_class],
                             outputs=[calibration_plot, calibration_df])
    confusion_provider.change(render_confusion, inputs=[evaluation_state, confusion_provider],
                              outputs=confusion_plot)
    for control in (slice_class, slice_metric):
        control.change(render_slices, inputs=[evaluation_state, slice_class, slice_metric],
                       outputs=[slice_plot, slice_df])
    for control in (acquisition_sort, acquisition_provider):
        control.change(render_acquisitions, inputs=[evaluation_state, acquisition_sort, acquisition_provider],
                       outputs=[acquisition_df, acquisition_id])

    def select_row(evt: gr.SelectData):
        return evt.row_value[0]

    acquisition_df.select(select_row, outputs=acquisition_id)
    acquisition_id.change(render_viewer, inputs=[evaluation_state, acquisition_id, baseline_t, candidate_t],
                          outputs=[acquisition_plot, acquisition_caption])

# "private" masque les fonctions, mais Gradio accepte encore les appels directs : c'est
# CLOSED_ROUTES qui les refuse.
for fn in demo.fns.values():
    fn.api_visibility = "private"


if __name__ == "__main__":
    port = int(os.environ.get("GRADIO_SERVER_PORT", 7860))
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    # À déclarer avant Gradio, qui prend tout "/".
    for route in CLOSED_ROUTES:
        for path in (route, route + "/{rest:path}"):
            app.api_route(path, methods=["GET", "HEAD", "POST"])(closed_route)
    # La doc passe par le même port que l'interface. À monter avant Gradio, qui prend tout "/".
    if DOCS_DIR.is_dir():
        # Sans la barre finale, les liens relatifs de la doc seraient cassés.
        app.get("/doc")(lambda: RedirectResponse("/doc/"))
        app.mount("/doc", StaticFiles(directory=DOCS_DIR, html=True))
    # Gradio n'enregistre l'historique que des fonctions publiques : la page serait vide.
    app = gr.mount_gradio_app(app, demo, path="/", server_port=port, css=CSS,
                              footer_links=["gradio", "settings"], run_history=False,
                              app_kwargs={"openapi_url": None},
                              theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
