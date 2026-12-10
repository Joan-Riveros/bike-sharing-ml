"""Descarga de los modelos desde el model repo de Hugging Face cuando faltan en local (Space o Render)."""
import os
from importlib.util import find_spec

from src.servicio import RUTAS_MODELO

MODEL_REPO = "JoanRiveros/bike-sharing-demand-modelos"
ARCHIVOS = {"evaluacion": "lgbm_final.joblib", "produccion": "prod/lgbm.joblib"}  # rutas dentro del model repo
# S6-T7b: modelos opcionales (ensamble, GRU, TCN, respaldo sin lags). Si el model repo no los tiene, esos predictores no se ofrecen.
OPCIONALES = ["lgbm_semillas.joblib", "lgbm_sin_lags.joblib", "prod/lgbm_sin_lags.joblib", "dl/tcn.pt", "dl/gru_embeddings.pt"]
REQUIEREN_TORCH = ("dl/",)  # sin torch (despliegue de Render) esos pesos no sirven: no se descargan


class ErrorModelos(RuntimeError):
    """No se pudieron obtener los modelos obligatorios; el mensaje es apto para mostrarlo al usuario."""


def _motivo(e: Exception) -> str:
    """Causa probable de un fallo de descarga, en una frase, sin imprimir nunca el token."""
    nombre = type(e).__name__
    if not os.environ.get("HF_TOKEN"):
        return (f"falta la variable de entorno HF_TOKEN (el model repo es privado; en Render se define en Environment con un token de "
                f"lectura de Hugging Face) [{nombre}]")
    if nombre in {"RepositoryNotFoundError", "GatedRepoError", "HfHubHTTPError"} or "401" in str(e) or "403" in str(e):
        return f"Hugging Face rechazó el token HF_TOKEN o este no tiene permiso de lectura sobre el repo [{nombre}]"
    return f"falló la conexión o la descarga con Hugging Face [{nombre}]"


def asegurar_modelos() -> list:
    """Si faltan los ``.joblib`` de ``servicio.RUTAS_MODELO``, los descarga del model repo. Devuelve los que descargó.

    En local, con los archivos presentes, no descarga nada. Usa el token de ``HF_TOKEN`` si existe. Descarga a ``models/`` del
    proyecto (en Render es escribible; el disco es efímero, así que en cada despliegue o reinicio con disco limpio se vuelve a bajar).
    ``ErrorModelos`` (un ``RuntimeError``) con un mensaje claro si falta el token, no hay permiso o falla la red.
    """
    faltan = [uso for uso, ruta in RUTAS_MODELO.items() if not ruta.exists()]
    if not faltan:
        return []
    destino = RUTAS_MODELO["evaluacion"].parent  # models/
    try:
        destino.mkdir(parents=True, exist_ok=True)
        escribible = os.access(destino, os.W_OK)
    except OSError:
        escribible = False
    if not escribible:
        raise ErrorModelos(f"No se puede escribir en {destino}, donde se guardan los modelos descargados de {MODEL_REPO}.")
    from huggingface_hub import hf_hub_download  # solo hace falta cuando hay que descargar
    token = os.environ.get("HF_TOKEN")
    for uso in faltan:
        try:
            hf_hub_download(repo_id=MODEL_REPO, filename=ARCHIVOS[uso], local_dir=destino, token=token)
        except Exception as e:
            raise ErrorModelos(f"No se pudo descargar {ARCHIVOS[uso]} de {MODEL_REPO}: {_motivo(e)}.") from e
    con_torch = find_spec("torch") is not None
    for archivo in OPCIONALES:  # solo en un entorno sin modelos (el Space, Render): en local nunca se intenta
        if archivo.startswith(REQUIEREN_TORCH) and not con_torch:
            continue
        if not (destino / archivo).exists():
            try:
                hf_hub_download(repo_id=MODEL_REPO, filename=archivo, local_dir=destino, token=token)
            except Exception:
                pass
    return faltan
