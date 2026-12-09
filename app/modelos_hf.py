"""Descarga de los modelos desde el model repo de Hugging Face cuando faltan en local (Space)."""
import os

from src.servicio import RUTAS_MODELO

MODEL_REPO = "JoanRiveros/bike-sharing-demand-modelos"
ARCHIVOS = {"evaluacion": "lgbm_final.joblib", "produccion": "prod/lgbm.joblib"}  # rutas dentro del model repo


def asegurar_modelos() -> list:
    """Si faltan los ``.joblib`` de ``servicio.RUTAS_MODELO``, los descarga del model repo. Devuelve los que descargó.

    En local, con los archivos presentes, no descarga nada. Usa el token de ``HF_TOKEN`` si existe.
    """
    faltan = [uso for uso, ruta in RUTAS_MODELO.items() if not ruta.exists()]
    if not faltan:
        return []
    from huggingface_hub import hf_hub_download  # solo hace falta cuando hay que descargar
    destino = RUTAS_MODELO["evaluacion"].parent  # models/
    for uso in faltan:
        try:
            hf_hub_download(repo_id=MODEL_REPO, filename=ARCHIVOS[uso], local_dir=destino, token=os.environ.get("HF_TOKEN"))
        except Exception as e:
            raise RuntimeError(f"No se pudo descargar {ARCHIVOS[uso]} de {MODEL_REPO}: {type(e).__name__}. "
                               "Si el repo es privado, defina el secreto HF_TOKEN.") from e
    return faltan
