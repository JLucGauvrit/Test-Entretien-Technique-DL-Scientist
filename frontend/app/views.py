"""Mise en forme des résultats de l'API : cartes HTML, lecture guidée, tableaux.

Aucun calcul de métrique ici : tout vient de l'API. On ne fait que choisir, formater et
formuler (ex. « l'intervalle à 95 % exclut 0 »).
"""

import html

import numpy as np
import pandas as pd

CLASSES = ("all", "vehicle-launcher", "vehicle-armored", "vehicle-military")
CLASS_LABELS = {"all": "Toutes classes", "vehicle-launcher": "Lanceurs (prioritaires)",
                "vehicle-armored": "Blindés", "vehicle-military": "Militaires"}
# Lignes et colonnes de la matrice de confusion, dans l'ordre d'affichage (« fond » en dernier).
CONFUSION_LABELS = {**{c: CLASS_LABELS[c] for c in CLASSES[1:]}, "background": "Fond"}
METRIC_LABELS = {"recall": "Rappel", "precision": "Précision"}
SLICE_LABELS = {"provider": "Fournisseur", "satellite": "Satellite", "gsd": "Résolution (GSD)",
                "off_nadir": "Angle hors nadir", "snow": "Neige", "cloud": "Nuages / brume"}
CRITERIA_LABELS = {
    "same_threshold": "Même seuil numérique",
    "same_fp": "Même charge analyste (≤ FP du baseline)",
    "same_precision": "Même précision",
    "same_recall": "Même rappel",
}
CLAIM = (0.57, 0.71)  # affirmation du collègue : rappel 57 % -> 71 % au seuil 0,5


def pct(x, digits: int = 1) -> str:
    return "—" if x is None or pd.isna(x) else f"{100 * x:.{digits}f} %"


def pts(x, digits: int = 1) -> str:
    return "—" if x is None or pd.isna(x) else f"{100 * x:+.{digits}f} pts"


def verdict(low: float, high: float) -> tuple[str, str]:
    """(classe CSS, libellé) d'une différence selon son intervalle à 95 %."""
    if pd.notna(low) and low > 0:
        return "good", "▲ Candidate meilleur"
    if pd.notna(high) and high < 0:
        return "bad", "▼ Candidate moins bon"
    return "neutral", "≈ Non établi"


def _bootstrap_row(ev: dict, cls: str, metric: str) -> dict:
    return next(r for r in ev["bootstrap_difference"] if r["class"] == cls and r["metric"] == metric)


def _overall(ev: dict) -> dict:
    return {r["source"]: r for r in ev["metrics_overall"]}


def _kpi(title: str, row: dict, note: str = "") -> str:
    css, label = verdict(row["delta_low"], row["delta_high"])
    return f"""
    <div class="kpi">
      <div class="kpi-title">{title}</div>
      <div class="kpi-values"><span class="dot baseline"></span>{pct(row['baseline'])}
        <span class="arrow">→</span><span class="dot candidate"></span>{pct(row['candidate'])}</div>
      <div class="kpi-delta">{pts(row['delta'])}
        <span class="ci">IC 95 % [{pts(row['delta_low'])} ; {pts(row['delta_high'])}]</span></div>
      <span class="badge {css}">{label}</span>
      <div class="kpi-note">P(candidate meilleur) = {pct(row['p_delta_positive'], 0)}{note}</div>
    </div>"""


def _workload_kpi(ev: dict, n_acq: int) -> str:
    overall = _overall(ev)
    fp_b, fp_c = overall["baseline"]["fp"] / n_acq, overall["candidate"]["fp"] / n_acq
    change = fp_c / fp_b - 1 if fp_b else np.nan
    change_text = "≈ 0 %" if abs(change) < 0.005 else f"{change:+.0%}"
    css = "bad" if change > 0.10 else "good" if change < -0.10 else "neutral"
    label = {"bad": "▼ Plus de fausses alertes", "good": "▲ Moins de fausses alertes",
             "neutral": "≈ Charge comparable"}[css]
    return f"""
    <div class="kpi">
      <div class="kpi-title">Fausses alertes par image · toutes classes</div>
      <div class="kpi-values"><span class="dot baseline"></span>{fp_b:.2f}
        <span class="arrow">→</span><span class="dot candidate"></span>{fp_c:.2f}</div>
      <div class="kpi-delta">{change_text}
        <span class="ci">{overall['baseline']['fp']} → {overall['candidate']['fp']} FP sur {n_acq} images</span></div>
      <span class="badge {css}">{label}</span>
      <div class="kpi-note">Coût direct pour les analystes (chaque alerte est revue)</div>
    </div>"""


def _claim_sentence(curves: pd.DataFrame) -> str:
    at_half = curves[np.isclose(curves["threshold"], 0.5)]
    if at_half.empty:
        return ""
    wide = at_half.pivot(index="class", columns="source", values="recall")
    distance = (wide["baseline"] - CLAIM[0]).abs() + (wide["candidate"] - CLAIM[1]).abs()
    best = distance.idxmin()
    overall = wide.loc["all"]
    text = (f"<b>Affirmation à vérifier</b> : au seuil 0,5, rappel 57 % → 71 %. "
            f"Mesuré ici toutes classes : <b>{pct(overall['baseline'])} → {pct(overall['candidate'])}</b>.")
    if best != "all" and distance[best] < 0.03:
        text += (f" Les chiffres annoncés correspondent à la classe <b>{CLASS_LABELS[best]}</b> "
                 f"({pct(wide.loc[best, 'baseline'])} → {pct(wide.loc[best, 'candidate'])}), "
                 "pas à l'ensemble.")
    return text


def _operating_sentence(ev: dict, cls: str, n_acq: int) -> str:
    rows = [r for r in ev["operating_points"] if r["class"] == cls and r["criterion"] == "same_fp"]
    if not rows or rows[0]["threshold"] is None:
        return ""
    r = rows[0]
    delta = r["recall"] - r["recall_reference"]
    already = abs(ev["config"]["confidence_threshold"]["candidate"] - r["threshold"]) < 0.005
    ci_note = ("intervalle dans les cartes ci-dessus" if already and cls == "all" else
               "sans intervalle de confiance : bouton « Candidate à même charge analyste » de "
               "l'onglet <i>Seuil de confiance</i> pour l'obtenir")
    text = (f"<b>À charge analyste égale</b> ({CLASS_LABELS[cls].lower()}, baseline à "
            f"{r['reference_threshold']:.2f}) : candidate réglé à <b>{r['threshold']:.2f}</b> "
            f"({r['fp']:.0f} FP contre {r['fp_reference']:.0f}), rappel "
            f"<b>{pct(r['recall_reference'])} → {pct(r['recall'])}</b> ({pts(delta)}, {ci_note}). ")
    if delta < 0.02:
        return text + ("Le gain observé au même seuil vient donc surtout d'un décalage des scores "
                       "du candidate, pas de meilleures détections.")
    return text + "Le gain résiste à l'égalisation de la charge analyste."


def _slice_sentence(ev: dict) -> str:
    rows = pd.DataFrame(ev["bootstrap_by_slice"])
    if rows.empty:
        return ""
    worse = rows[(rows["delta_high"] < 0) & (rows["class"].isin(["all", "vehicle-launcher"]))]
    if worse.empty:
        return ("<b>Sous-groupes</b> : aucun fournisseur, satellite ou condition d'acquisition où le "
                "candidate est significativement moins bon (toutes classes et lanceurs).")
    items = [f"{METRIC_LABELS[r['metric']].lower()} {CLASS_LABELS[r['class']].lower()} · "
             f"{SLICE_LABELS.get(r['slice'], r['slice']).lower()} {html.escape(str(r['group']))} "
             f"({pts(r['delta'])})"
             for r in worse.sort_values("delta").head(6).to_dict("records")]
    return ("<b>Sous-groupes où le candidate est significativement moins bon</b> : "
            + " ; ".join(items) + (f" (et {len(worse) - 6} autres)" if len(worse) > 6 else "")
            + ". Voir l'onglet <i>Sous-groupes</i> (attention aux comparaisons multiples).")


def summary_html(ev: dict, curves: pd.DataFrame) -> str:
    config = ev["config"]
    n_acq = config["dataset"]["n_acquisitions"]
    t = config["confidence_threshold"]
    header = (f"<div class='config-line'>Jeu <b>{html.escape(config['dataset_id'])}</b> · "
              f"{n_acq} images · {config['dataset']['n_sites']} sites · IoU ≥ {config['iou_threshold']:.2f} · "
              f"seuils <span class='dot baseline'></span>baseline <b>{t['baseline']:.2f}</b> / "
              f"<span class='dot candidate'></span>candidate <b>{t['candidate']:.2f}</b> · "
              f"bootstrap {config['n_bootstrap']} tirages par site</div>")
    cards = "".join([
        _kpi("Rappel · toutes classes", _bootstrap_row(ev, "all", "recall")),
        _kpi("Rappel · lanceurs (prioritaires)", _bootstrap_row(ev, "vehicle-launcher", "recall")),
        _kpi("Précision · toutes classes", _bootstrap_row(ev, "all", "precision")),
        _workload_kpi(ev, n_acq),
    ])
    reading = [s for s in (_claim_sentence(curves), _operating_sentence(ev, "all", n_acq),
                           _operating_sentence(ev, "vehicle-launcher", n_acq), _slice_sentence(ev)) if s]
    items = "".join(f"<li>{s}</li>" for s in reading)
    return (f"{header}<div class='kpi-grid'>{cards}</div>"
            f"<div class='reading'><div class='reading-title'>Lecture guidée</div><ul>{items}</ul>"
            "<div class='reading-foot'>IC 95 % : bootstrap apparié par site (les images d'un même "
            "site ne sont pas indépendantes). « Non établi » = l'intervalle contient 0.</div></div>")


def class_rows(ev: dict) -> pd.DataFrame:
    """Lignes du graphique en forêt par classe (rappel puis précision)."""
    rows = pd.DataFrame(ev["bootstrap_difference"])
    rows["label"] = rows["metric"].map(METRIC_LABELS) + " · " + rows["class"].map(CLASS_LABELS)
    rows["order"] = rows["class"].map({c: i for i, c in enumerate(CLASSES)})
    return rows.sort_values(["metric", "order"], ascending=[False, True])


def class_table(ev: dict) -> pd.DataFrame:
    rows = class_rows(ev)
    counts = pd.DataFrame(ev["metrics_by_class"])
    totals = pd.DataFrame(ev["metrics_overall"]).assign(**{"class": "all"})
    counts = pd.concat([totals, counts]).set_index(["class", "source"])
    out = []
    for _, r in rows.iterrows():
        b, c = counts.loc[(r["class"], "baseline")], counts.loc[(r["class"], "candidate")]
        out.append({
            "Classe": CLASS_LABELS[r["class"]], "Métrique": METRIC_LABELS[r["metric"]],
            "Baseline": pct(r["baseline"]), "Candidate": pct(r["candidate"]), "Δ": pts(r["delta"]),
            "IC 95 %": f"[{pts(r['delta_low'])} ; {pts(r['delta_high'])}]",
            "P(Δ > 0)": pct(r['p_delta_positive'], 0),
            "Lecture": verdict(r["delta_low"], r["delta_high"])[1],
            "TP / FP / FN baseline": f"{int(b['tp'])} / {int(b['fp'])} / {int(b['fn'])}",
            "TP / FP / FN candidate": f"{int(c['tp'])} / {int(c['fp'])} / {int(c['fn'])}",
        })
    return pd.DataFrame(out)


def _score(x) -> str:
    """F1 sur 3 décimales, tiret s'il n'est pas défini."""
    return "—" if x is None or pd.isna(x) else f"{x:.3f}"


def quality_table(ev: dict, curves: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    """AP et F1 par classe, baseline / candidate ; la ligne « toutes classes » donne le mAP.

    Le F1 est lu sur les courbes, au seuil des curseurs puis au meilleur seuil de chaque
    modèle : comparer les deux montre la part de l'écart qui vient seulement du seuil.
    """
    ap = {(r["source"], r["class"]): r["ap"] for r in ev["average_precision"]}
    out = []
    for cls in CLASSES:
        f1, best = {}, {}
        for model, threshold in thresholds.items():
            curve = curves[(curves["source"] == model) & (curves["class"] == cls)]
            curve = curve.dropna(subset=["f1"])
            if curve.empty:  # classe absente du jeu
                f1[model], best[model] = None, "—"
                continue
            f1[model] = curve.loc[(curve["threshold"] - threshold).abs().idxmin(), "f1"]
            top = curve.loc[curve["f1"].idxmax()]
            best[model] = f"{_score(top['f1'])} (seuil {top['threshold']:.2f})"
        ap_b, ap_c = (ap.get((model, cls)) for model in ("baseline", "candidate"))
        delta = None if ap_b is None or ap_c is None else ap_c - ap_b
        out.append({
            "Classe": "Toutes classes (AP = mAP)" if cls == "all" else CLASS_LABELS[cls],
            "AP baseline": pct(ap_b), "AP candidate": pct(ap_c), "Δ AP": pts(delta),
            f"F1 baseline à {thresholds['baseline']:.2f}": _score(f1["baseline"]),
            f"F1 candidate à {thresholds['candidate']:.2f}": _score(f1["candidate"]),
            "F1 max baseline": best["baseline"], "F1 max candidate": best["candidate"],
        })
    return pd.DataFrame(out)


def calibration_table(ev: dict, cls: str) -> pd.DataFrame:
    """Une ligne par tranche de score : part de détections correctes et effectif de chaque modèle."""
    rows = {(r["bin_start"], r["source"]): r for r in ev["calibration"] if r["class"] == cls}

    def cell(start, model):
        r = rows.get((start, model))
        return f"{pct(r['precision'], 0)} ({r['tp']} / {r['n']})" if r else "—"

    return pd.DataFrame([
        {"Score annoncé": f"{start:.1f} – {start + 0.1:.1f}",
         "Correctes baseline": cell(start, "baseline"), "Correctes candidate": cell(start, "candidate")}
        for start in sorted({start for start, _ in rows})])


def operating_table(ev: dict, cls: str, n_acq: int) -> pd.DataFrame:
    rows = [r for r in ev["operating_points"] if r["class"] == cls]
    out = []
    for r in rows:
        found = r["threshold"] is not None
        out.append({
            "Critère": CRITERIA_LABELS[r["criterion"]],
            "Seuil candidate": f"{r['threshold']:.2f}" if found else "introuvable",
            "Rappel candidate": pct(r["recall"]) if found else "—",
            "Rappel baseline": pct(r["recall_reference"]),
            "Δ rappel": pts(r["recall"] - r["recall_reference"]) if found else "—",
            "Précision cand. / base.": f"{pct(r['precision'])} / {pct(r['precision_reference'])}" if found else "—",
            "FP / image cand. / base.": (f"{r['fp'] / n_acq:.2f} / {r['fp_reference'] / n_acq:.2f}"
                                         if found else "—"),
        })
    return pd.DataFrame(out)


def operating_threshold(ev: dict, cls: str, criterion: str) -> float | None:
    for r in ev["operating_points"]:
        if r["class"] == cls and r["criterion"] == criterion:
            return r["threshold"]
    return None


def slice_rows(ev: dict, cls: str, metric: str) -> pd.DataFrame:
    rows = pd.DataFrame(ev["bootstrap_by_slice"])
    rows = rows[(rows["class"] == cls) & (rows["metric"] == metric)].copy()
    rows["slice_order"] = rows["slice"].map({s: i for i, s in enumerate(SLICE_LABELS)})
    rows["label"] = rows["slice"].map(SLICE_LABELS) + " · " + rows["group"].astype(str)
    return rows.sort_values(["slice_order", "group"])


def slice_table(rows: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Découpage": rows["slice"].map(SLICE_LABELS), "Groupe": rows["group"],
        "Sites": rows["n_sites"], "Objets": rows["n_gt"],
        "Baseline": rows["baseline"].map(pct), "Candidate": rows["candidate"].map(pct),
        "Δ": rows["delta"].map(pts),
        "IC 95 %": [f"[{pts(a)} ; {pts(b)}]" for a, b in zip(rows["delta_low"], rows["delta_high"])],
        "Lecture": [verdict(a, b)[1] for a, b in zip(rows["delta_low"], rows["delta_high"])],
    })


ACQUISITION_SORTS = {
    "Candidate perd le plus de véhicules": ("delta_found", True),
    "Candidate trouve le plus de véhicules en plus": ("delta_found", False),
    "Candidate ajoute le plus de fausses alertes": ("delta_fp", False),
    "Le plus de véhicules manqués (candidate)": ("fn_candidate", False),
    "Le plus d'objets": ("n_gt", False),
}


def acquisition_table(ev: dict, sort: str, provider: str = "Tous") -> pd.DataFrame:
    table = pd.DataFrame(ev["metrics_by_acquisition"])
    if provider != "Tous":
        table = table[table["provider"] == provider]
    column, ascending = ACQUISITION_SORTS[sort]
    table = table.sort_values([column, "acquisition_id"], ascending=[ascending, True])
    return table[["acquisition_id", "site_id", "date", "provider", "satellite", "n_gt",
                  "tp_baseline", "tp_candidate", "delta_found", "fp_baseline", "fp_candidate",
                  "delta_fp", "snow_cover_pct", "cloud_haze_pct", "off_nadir_deg", "gsd_m"]].rename(
        columns={"acquisition_id": "Acquisition", "site_id": "Site", "date": "Date",
                 "provider": "Fournisseur", "satellite": "Satellite", "n_gt": "Objets",
                 "tp_baseline": "Trouvés base.", "tp_candidate": "Trouvés cand.",
                 "delta_found": "Δ trouvés", "fp_baseline": "FP base.", "fp_candidate": "FP cand.",
                 "delta_fp": "Δ FP", "snow_cover_pct": "Neige %", "cloud_haze_pct": "Nuages %",
                 "off_nadir_deg": "Hors nadir °", "gsd_m": "GSD m"})


def acquisition_caption(detections: dict) -> str:
    a = detections["acquisition"]
    return (f"**{a['acquisition_id']}** · site {a['site_id']} · {str(a['date'])[:10]} · "
            f"{a['provider']} {a['satellite']} · GSD {a['gsd_m']} m · hors nadir {a['off_nadir_deg']}° · "
            f"neige {a['snow_cover_pct']} % · nuages {a['cloud_haze_pct']} %  \n"
            "Coordonnées en mètres autour du centre du site. Survoler un polygone pour son score ; "
            "zoomer à la souris (double-clic pour revenir).")


def dataset_html(summary: dict, dataset_id: str) -> str:
    objects = summary["n_objects"]
    rows = "".join(
        f"<tr><td>{CLASS_LABELS[c]}</td>" + "".join(f"<td>{objects[s][c]}</td>" for s in objects) + "</tr>"
        for c in CLASSES[1:])
    totals = "".join(f"<td><b>{sum(objects[s].values())}</b></td>" for s in objects)
    warnings = "".join(f"<li>{html.escape(w)}</li>" for w in summary.get("warnings", []))
    return f"""
    <div class="kpi-grid small">
      <div class="kpi"><div class="kpi-title">Jeu</div><div class="kpi-values">{html.escape(dataset_id)}</div></div>
      <div class="kpi"><div class="kpi-title">Images (acquisitions)</div><div class="kpi-values">{summary['n_acquisitions']}</div></div>
      <div class="kpi"><div class="kpi-title">Sites</div><div class="kpi-values">{summary['n_sites']}</div></div>
    </div>
    <table class="counts"><thead><tr><th>Classe</th><th>Vérité terrain</th>
      <th><span class="dot baseline"></span>Baseline</th><th><span class="dot candidate"></span>Candidate</th></tr></thead>
      <tbody>{rows}<tr><td><b>Total</b></td>{totals}</tr></tbody></table>
    {"<div class='warn'><b>Avertissements</b><ul>" + warnings + "</ul></div>" if warnings else ""}"""
