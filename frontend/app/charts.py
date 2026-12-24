"""Graphiques plotly de l'interface.

Couleurs : baseline et candidate gardent la même couleur dans tous les graphiques
(places 1 et 2 d'une palette validée daltonisme). Vert / rouge sont réservés aux statuts
(trouvé / manqué, différence significative) et toujours accompagnés d'un libellé.
Fonds transparents et grilles semi-transparentes : lisible en thème clair comme sombre.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

MODELS = ("baseline", "candidate")
COLORS = {"baseline": "#257de0", "candidate": "#f47230"}
LABELS = {"baseline": "Baseline (production)", "candidate": "Candidate"}
GOOD, CRITICAL, WARNING, NEUTRAL = "#0aac23", "#dc3c3d", "#f2a600", "#9c9c9c"
FP_COLOR = "#6a4ce2"  # violet : fausses alertes dans la vue image (distinct des deux modèles)
INK = "#666666"
GRID = "rgba(128,128,128,0.18)"
AXIS = "rgba(128,128,128,0.45)"


def _style(fig: go.Figure, height: int = 380, title: str | None = None,
           legend_below: bool = False) -> go.Figure:
    """Style commun. legend_below : pour les figures à panneaux, dont les titres de panneau
    occupent le haut (la légende irait dessus)."""
    legend = (dict(orientation="h", yanchor="top", y=-0.2, x=0, title=None) if legend_below
              else dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None))
    top = (85 if title else 50) if not legend_below else (90 if title else 50)
    fig.update_layout(
        height=height,
        title=dict(text=title, x=0, xanchor="left", yref="container", y=0.985, yanchor="top",
                   font=dict(size=15)) if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", size=12, color=INK),
        margin=dict(l=10, r=10, t=top, b=90 if legend_below else 10),
        legend=legend, hoverlabel=dict(font_size=12),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, showline=True)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, showline=True)
    return fig


def empty(message: str = "Lancer une évaluation", height: int = 300) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=14, color=INK),
                       xref="paper", yref="paper", x=0.5, y=0.5)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _style(fig, height)


def _curve(curves: pd.DataFrame, model: str, cls: str) -> pd.DataFrame:
    return curves[(curves["source"] == model) & (curves["class"] == cls)].sort_values("threshold")


def _at(curve: pd.DataFrame, threshold: float) -> pd.Series:
    return curve.iloc[(curve["threshold"] - threshold).abs().argmin()]


def threshold_figure(curves: pd.DataFrame, cls: str, thresholds: dict, n_acquisitions: int) -> go.Figure:
    """Rappel et fausses alertes par image selon le seuil (deux panneaux, un axe chacun)."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                        subplot_titles=("Rappel (part des véhicules trouvés)",
                                        "Fausses alertes par image (charge analyste)"))
    for model in MODELS:
        curve = _curve(curves, model, cls)
        point = _at(curve, thresholds[model])
        fp_rate = curve["fp"] / n_acquisitions
        for col, y, y_point, fmt in ((1, curve["recall"], point["recall"], ".1%"),
                                     (2, fp_rate, point["fp"] / n_acquisitions, ".2f")):
            fig.add_trace(go.Scatter(
                x=curve["threshold"], y=y, mode="lines", name=LABELS[model], legendgroup=model,
                showlegend=col == 1, line=dict(color=COLORS[model], width=2),
                hovertemplate=f"{LABELS[model]}<br>seuil %{{x:.2f}} : %{{y:{fmt}}}<extra></extra>"),
                row=1, col=col)
            fig.add_trace(go.Scatter(
                x=[point["threshold"]], y=[y_point], mode="markers+text", showlegend=False,
                legendgroup=model, text=[f"{y_point:{fmt}}"], textposition="top right",
                textfont=dict(color=INK),
                marker=dict(color=COLORS[model], size=11, line=dict(color="white", width=2)),
                hovertemplate=f"{LABELS[model]} au seuil choisi %{{x:.2f}} : %{{y:{fmt}}}<extra></extra>"),
                row=1, col=col)
    fig.update_xaxes(title_text="Seuil de confiance", range=[0, 1])
    fig.update_yaxes(tickformat=".0%", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(rangemode="tozero", row=1, col=2)
    return _style(fig, 440, legend_below=True)


def pr_figure(curves: pd.DataFrame, cls: str, thresholds: dict) -> go.Figure:
    """Précision en fonction du rappel : le seuil se déplace le long de chaque courbe."""
    fig = go.Figure()
    for model in MODELS:
        curve = _curve(curves, model, cls).dropna(subset=["precision"])
        point = _at(curve, thresholds[model])
        fig.add_trace(go.Scatter(
            x=curve["recall"], y=curve["precision"], mode="lines", name=LABELS[model],
            line=dict(color=COLORS[model], width=2), customdata=curve["threshold"],
            hovertemplate="seuil %{customdata:.2f}<br>rappel %{x:.1%}<br>précision %{y:.1%}<extra>"
                          + LABELS[model] + "</extra>"))
        fig.add_trace(go.Scatter(
            x=[point["recall"]], y=[point["precision"]], mode="markers+text", showlegend=False,
            text=[f"seuil {point['threshold']:.2f}"], textposition="bottom left",
            textfont=dict(color=INK),
            marker=dict(color=COLORS[model], size=11, line=dict(color="white", width=2)),
            hovertemplate=f"{LABELS[model]} au seuil choisi<br>rappel %{{x:.1%}}<br>"
                          "précision %{y:.1%}<extra></extra>"))
    fig.update_xaxes(title_text="Rappel", tickformat=".0%")
    fig.update_yaxes(title_text="Précision", tickformat=".0%")
    return _style(fig, 400, "Compromis précision / rappel")


def histogram_figure(histograms: pd.DataFrame, cls: str, thresholds: dict) -> go.Figure:
    """Distribution des scores des vrais et faux positifs, un panneau par modèle."""
    table = histograms if cls == "all" else histograms[histograms["class"] == cls]
    table = table.groupby(["source", "status", "bin_start"], as_index=False)["count"].sum()
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=[LABELS[m] for m in MODELS])
    for col, model in enumerate(MODELS, start=1):
        for status, color, label in (("TP", GOOD, "Vrais positifs"), ("FP", CRITICAL, "Fausses alertes")):
            part = table[(table["source"] == model) & (table["status"] == status)]
            fig.add_trace(go.Bar(
                x=part["bin_start"] + 0.01, y=part["count"], name=label, legendgroup=status,
                showlegend=col == 1, marker=dict(color=color, line=dict(width=0)), opacity=0.85,
                hovertemplate=f"{label}<br>score %{{x:.2f}} : %{{y}}<extra>{LABELS[model]}</extra>"),
                row=1, col=col)
        fig.add_vline(x=thresholds[model], line=dict(color=COLORS[model], width=2, dash="dash"),
                      annotation_text=f"seuil {thresholds[model]:.2f}", annotation_position="top left",
                      row=1, col=col)
    fig.update_layout(barmode="stack", bargap=0.08)
    fig.update_xaxes(title_text="Score de confiance", range=[0, 1])
    return _style(fig, 440, "Où chaque modèle place ses scores", legend_below=True)


def calibration_figure(table: pd.DataFrame, cls: str) -> go.Figure:
    """Part de détections correctes selon le score annoncé, un point par tranche de score.

    Sur la diagonale, le score dit vrai. En dessous, le modèle est trop confiant ; au-dessus,
    il est trop prudent.

    table : colonnes source, class, bin_start, n, tp, mean_score, precision.
    """
    table = table[table["class"] == cls]
    if table.empty:
        return empty("Aucune prédiction pour cette classe")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Calibration parfaite",
                             line=dict(color=NEUTRAL, width=1.5, dash="dash"), hoverinfo="skip"))
    for model in MODELS:
        part = table[table["source"] == model].sort_values("bin_start")
        fig.add_trace(go.Scatter(
            x=part["mean_score"], y=part["precision"], mode="lines+markers", name=LABELS[model],
            line=dict(color=COLORS[model], width=2),
            marker=dict(size=9, line=dict(color="white", width=1.5)), customdata=part[["tp", "n"]],
            hovertemplate="score moyen %{x:.2f}<br>correctes %{y:.1%} "
                          "(%{customdata[0]} sur %{customdata[1]})<extra>" + LABELS[model] + "</extra>"))
    fig.update_xaxes(title_text="Score annoncé (moyenne de la tranche)", range=[0, 1])
    fig.update_yaxes(title_text="Détections correctes", tickformat=".0%", range=[0, 1.02])
    return _style(fig, 460)


def forest_figure(rows: pd.DataFrame, label_col: str = "label", title: str | None = None,
                  unit: str = "pts") -> go.Figure:
    """Différence candidate − baseline et son intervalle à 95 %, une ligne par groupe.

    Marque verte si l'intervalle est entièrement > 0, rouge s'il est entièrement < 0,
    grise sinon (différence non établie) ; le libellé de la légende le dit aussi.
    """
    if rows.empty:
        return empty("Aucune donnée pour cette sélection")
    rows = rows.iloc[::-1]  # première ligne en haut
    delta, low, high = (100 * rows[c] for c in ("delta", "delta_low", "delta_high"))
    status = np.select([low > 0, high < 0], ["better", "worse"], "unsure")
    fig = go.Figure()
    for key, color, label in (("better", GOOD, "▲ Candidate meilleur (IC 95 % > 0)"),
                              ("worse", CRITICAL, "▼ Candidate moins bon (IC 95 % < 0)"),
                              ("unsure", NEUTRAL, "≈ Différence non établie")):
        mask = status == key
        if not mask.any():
            continue
        part = rows[mask]
        fig.add_trace(go.Scatter(
            x=delta[mask], y=part[label_col], mode="markers", name=label,
            marker=dict(color=color, size=10, symbol="diamond", line=dict(color="white", width=1.5)),
            error_x=dict(type="data", symmetric=False, array=(high - delta)[mask],
                         arrayminus=(delta - low)[mask], color=color, thickness=2, width=4),
            customdata=np.stack([low[mask], high[mask], 100 * part["baseline"],
                                 100 * part["candidate"], part.get("n_sites", pd.Series(np.nan, index=part.index)),
                                 part.get("n_gt", pd.Series(np.nan, index=part.index))], axis=-1),
            hovertemplate=("<b>%{y}</b><br>Δ %{x:+.1f} " + unit + " [%{customdata[0]:+.1f} ; "
                           "%{customdata[1]:+.1f}]<br>baseline %{customdata[2]:.1f} % → "
                           "candidate %{customdata[3]:.1f} %<br>%{customdata[4]} sites, "
                           "%{customdata[5]} objets<extra></extra>")))
    fig.add_vline(x=0, line=dict(color=AXIS, width=1.5))
    fig.update_xaxes(title_text=f"Candidate − baseline ({unit})", ticksuffix="")
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=list(rows[label_col]))
    return _style(fig, max(260, 34 * len(rows) + 120), title)


def confusion_figure(table: pd.DataFrame, labels: dict[str, str]) -> go.Figure:
    """Matrice de confusion, baseline à gauche et candidate à droite.

    Vraie classe en ligne, classe prédite en colonne. Le pourcentage et la couleur se lisent
    par ligne : part des objets de cette vraie classe (sur la ligne du fond : répartition des
    fausses alertes). Même échelle de couleur pour les deux modèles.

    table : colonnes source, true_class, predicted_class, count (une case absente vaut 0).
    labels : classe -> libellé affiché, dans l'ordre d'affichage, le fond en dernier.
    """
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=[LABELS[m] for m in MODELS])
    names = list(labels.values())
    for col, model in enumerate(MODELS, start=1):
        # sum : additionne les fournisseurs quand la table en contient plusieurs
        counts = (table[table["source"] == model]
                  .pivot_table(index="true_class", columns="predicted_class", values="count", aggfunc="sum")
                  .reindex(index=list(labels), columns=list(labels)).fillna(0).astype(int))
        shares = counts.div(counts.sum(axis=1), axis=0).fillna(0).to_numpy(copy=True)
        text = [[f"<b>{n}</b><br>{share:.0%}" for n, share in zip(*row)]
                for row in zip(counts.to_numpy(), shares)]
        shares[-1, -1], text[-1][-1] = np.nan, ""  # fond / fond : rien à compter, case vide
        fig.add_trace(go.Heatmap(
            z=shares, x=names, y=names, text=text, texttemplate="%{text}",
            textfont=dict(color="#1a1a1a"), zmin=0, zmax=1,
            colorscale=[[0, "#eaf2fc"], [1, "#5b9be6"]], showscale=False,
            xgap=2, ygap=2, hoverongaps=False,
            hovertemplate="Réel : %{y}<br>Prédit : %{x}<br>%{text} de la ligne"
                          f"<extra>{LABELS[model]}</extra>"),
            row=1, col=col)
    fig.update_xaxes(title_text="Classe prédite")
    fig.update_yaxes(autorange="reversed")  # première classe en haut
    fig.update_yaxes(title_text="Vraie classe", row=1, col=1)
    return _style(fig, 440)


def _polygons(items: list[dict], hover) -> tuple[list, list, list]:
    """Anneaux de plusieurs polygones dans une seule trace (séparés par None)."""
    xs, ys, texts = [], [], []
    for item in items:
        for ring in item["rings"]:
            xs += [p[0] for p in ring] + [None]
            ys += [p[1] for p in ring] + [None]
            texts += [hover(item)] * len(ring) + [None]
    return xs, ys, texts


def acquisition_figure(detections: dict) -> go.Figure:
    """Vérité terrain et prédictions d'une image, baseline à gauche, candidate à droite."""
    thresholds = detections["thresholds"]
    titles = []
    for model in MODELS:
        d = detections[model]
        n_found = sum(g["status"] == "found" for g in d["ground_truth"])
        n_fp = sum(p["status"] == "FP" for p in d["predictions"])
        titles.append(f"{LABELS[model]} · seuil {thresholds[model]:.2f}<br>"
                      f"<span style='font-size:12px'>{n_found}/{len(d['ground_truth'])} trouvés · "
                      f"{n_fp} fausses alertes</span>")
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True,
                        horizontal_spacing=0.03, subplot_titles=titles)

    # À l'échelle d'un site (~1 km) un véhicule de 4 m est invisible : chaque objet a aussi
    # un marqueur en son centre (symbole différent par statut, pas seulement une couleur) ;
    # le contour exact apparaît en zoomant.
    layers = (  # (liste, statut, nom, couleur, trait, remplissage, symbole, taille)
        ("ground_truth", "found", "Véhicule trouvé", GOOD, "solid", 0.15, "circle-open", 13),
        ("ground_truth", "missed", "Véhicule manqué", CRITICAL, "solid", 0.35, "circle-x-open", 15),
        ("predictions", "TP", "Détection correcte", None, "dash", 0.0, "diamond", 7),
        ("predictions", "FP", "Fausse alerte", FP_COLOR, "dash", 0.25, "x-thin-open", 10),
        ("predictions", "below", "Prédiction sous le seuil", NEUTRAL, "dot", 0.0, "circle", 4),
    )
    in_legend = set()
    for col, model in enumerate(MODELS, start=1):
        for kind, status, name, color, dash, fill, symbol, size in layers:
            items = [i for i in detections[model][kind] if i["status"] == status]
            if not items:
                continue
            color = color or COLORS[model]
            show = status not in in_legend
            in_legend.add(status)
            if kind == "ground_truth":
                hover = lambda i: f"Vérité terrain · {i['class']}<br>" + (
                    f"trouvé (score {i['matched_score']:.2f})" if i["status"] == "found"
                    else "manqué" + (f" (meilleur score apparié {i['matched_score']:.2f})"
                                     if i["matched_score"] is not None else ""))
            else:
                hover = lambda i: f"Prédiction · {i['class']}<br>score {i['score']:.2f} · IoU {i['iou']:.2f}"
            xs, ys, texts = _polygons(items, hover)
            rgb = tuple(int(color[k:k + 2], 16) for k in (1, 3, 5))
            fig.add_trace(go.Scatter(
                x=xs, y=ys, text=texts, mode="lines", name=name, legendgroup=status, showlegend=False,
                line=dict(color=color, width=2.5 if status == "missed" else 1.8, dash=dash),
                fill="toself" if fill else None, fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{fill})",
                hoveron="points", hovertemplate="%{text}<extra></extra>"),
                row=1, col=col)
            centers = [_center(i["rings"]) for i in items]
            fig.add_trace(go.Scatter(
                x=[c[0] for c in centers], y=[c[1] for c in centers], mode="markers",
                name=name, legendgroup=status, showlegend=show,
                marker=dict(symbol=symbol, size=size, color=color, line=dict(color=color, width=2)),
                text=[hover(i) for i in items], hovertemplate="%{text}<extra></extra>"),
                row=1, col=col)
    # mêmes axes pour les deux panneaux (y partagé par make_subplots, x lié ici), échelle 1:1
    fig.update_layout(xaxis2=dict(matches="x"))
    fig.update_xaxes(title_text="mètres (est)")
    fig.update_xaxes(scaleanchor="y", scaleratio=1, constrain="domain", row=1, col=1)
    fig.update_yaxes(title_text="mètres (nord)", row=1, col=1)
    _style(fig, 640)
    fig.update_layout(legend=dict(orientation="v", yanchor="top", y=1, x=1.01), margin=dict(t=80))
    return fig


def _center(rings: list) -> tuple[float, float]:
    points = [p for ring in rings for p in ring[:-1]] or [[float("nan"), float("nan")]]
    return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))
