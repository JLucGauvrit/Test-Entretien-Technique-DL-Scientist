import os
from pathlib import Path

import gradio as gr
import requests

API_URL = os.environ.get("API_URL", "http://localhost:8000")


def call_api(method: str, path: str, **kwargs) -> dict:
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=120, **kwargs)
    except requests.RequestException as error:
        raise gr.Error(f"Backend injoignable ({API_URL}) : {error}")
    if not response.ok:
        raise gr.Error(response.json().get("detail", response.text))
    return response.json()


def default_summary() -> dict:
    return call_api("GET", "/datasets/default/summary")


def upload_dataset(zip_path: str | None) -> dict:
    if zip_path is None:
        raise gr.Error("Dépose d'abord une archive .zip")
    with open(zip_path, "rb") as f:
        return call_api("POST", "/datasets", files={"file": (Path(zip_path).name, f, "application/zip")})


with gr.Blocks(title="Detector evaluation") as demo:
    gr.Markdown("# Évaluation baseline vs candidate")

    with gr.Tab("Jeu de test fourni"):
        load_button = gr.Button("Charger data/")
        default_output = gr.JSON(label="Résumé")
        load_button.click(default_summary, outputs=default_output)

    with gr.Tab("Nouveau jeu de données"):
        gr.Markdown(
            "Dépose un **.zip** organisé comme `data/` : `acquisitions.csv` + dossiers "
            "`ground_truth/`, `baseline/`, `candidate/` avec un `<acquisition_id>.geojson` par acquisition."
        )
        zip_input = gr.File(label="Archive .zip", file_types=[".zip"])
        upload_output = gr.JSON(label="Résumé (garde le dataset_id pour l'évaluation)")
        zip_input.upload(upload_dataset, inputs=zip_input, outputs=upload_output)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("GRADIO_SERVER_PORT", 7860)))
