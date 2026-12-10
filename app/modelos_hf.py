"""Descarga de los modelos desde el model repo de Hugging Face cuando faltan en local (Space)."""
import os

from src.servicio import RUTAS_MODELO

MODEL_REPO = "JoanRiveros/bike-sharing-demand-modelos"
ARCHIVOS = {"evaluacion": "lgbm_final.joblib", "produccion": "prod/lgbm.joblib"}  # rutas dentro del model repo
# S6-T7b: modelos opcionales (ensamble, GRU, TCN, respaldo sin lags). Si el model repo no los tiene, esos predictores no se ofrecen.
OPCIONALES = ["lgbm_semillas.joblib", "lgbm_sin_lags.joblib", "prod/lgbm_sin_lags.joblib", "dl/tcn.pt", "dl/gru_embeddings.pt"]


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
    for archivo in OPCIONALES:  # solo en un entorno sin modelos (el Space): en local nunca se intenta
        if not (destino / archivo).exists():
            try:
                hf_hub_download(repo_id=MODEL_REPO, filename=archivo, local_dir=destino, token=os.environ.get("HF_TOKEN"))
            except Exception:
                pass
    return faltan
