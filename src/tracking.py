"""Seguimiento de experimentos con MLflow (plan de la Parte II, §3.4).

Este módulo es el **único** punto del proyecto que habla con MLflow. Los notebooks y scripts
llaman a ``registrar_ejecucion`` y no importan ``mlflow`` directamente.

Las rutas salen de ``config.config.RAIZ``: funciona igual desde la raíz del repositorio que desde ``notebooks/``.
El registro vive en ``mlflow.db`` (SQLite) y los artefactos en ``mlruns/``; ambos están fuera de Git.
"""
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import joblib
import pandas as pd

from config.config import CONFIG, RAIZ

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # antes de importar mlflow
import mlflow  # noqa: E402

TRACKING_URI = "sqlite:///" + (RAIZ / "mlflow.db").as_posix()
DIR_ARTEFACTOS = RAIZ / "mlruns"
EXPERIMENTOS = ("parte2-validacion", "parte2-test-final", "parte2-produccion")
TAGS_OBLIGATORIOS = ("tarea", "ficha", "modelo", "protocolo")


def configurar_mlflow() -> None:
    """Fija el tracking URI y crea los experimentos que falten (artefactos en ``mlruns/<experimento>``).

    No depende del directorio actual. Se puede llamar varias veces.
    """
    mlflow.set_tracking_uri(TRACKING_URI)
    cliente = mlflow.MlflowClient()
    for nombre in EXPERIMENTOS:
        if cliente.get_experiment_by_name(nombre) is None:
            cliente.create_experiment(nombre, artifact_location=(DIR_ARTEFACTOS / nombre).as_uri())


def hash_datos(ruta=None) -> str:
    """SHA-256 (hexadecimal) de ``hour.csv``; por defecto ``CONFIG["ruta_hour"]``."""
    ruta = Path(CONFIG["ruta_hour"] if ruta is None else ruta)
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def commit_actual() -> str:
    """Hash corto de ``git HEAD``; con cambios sin commit agrega ``-dirty``. Si git no está disponible: ``desconocido``."""
    try:
        def git(*args):
            return subprocess.run(["git", *args], cwd=RAIZ, capture_output=True, text=True, check=True).stdout.strip()
        commit = git("rev-parse", "--short", "HEAD")
        return commit + ("-dirty" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"


def registrar_ejecucion(nombre: str, experimento: str, tags: dict, params: dict,
                        por_fold: pd.DataFrame | None = None, metricas: dict | None = None,
                        artefactos: list | None = None, modelo=None) -> str:
    """Registra una ejecución en MLflow según §3.4 y devuelve su ``run_id``.

    ``tags`` debe incluir ``TAGS_OBLIGATORIOS``; se agregan solos ``datos_sha256`` y ``git_commit``.
    ``por_fold`` es el DataFrame de ``validar_temporal``: se registran ``rmsle_media``, ``rmsle_std``,
    ``rmsle_fold_1..k``, ``rmse_media``, ``mae_media`` y ``r2_media``. ``metricas`` agrega otras (p. ej. del test).
    ``artefactos`` son rutas de archivos a adjuntar (p. ej. el OOF). ``modelo`` se guarda con joblib
    (``modelo.joblib``), el mismo formato que ``src/predict.py``.
    """
    if experimento not in EXPERIMENTOS:
        raise ValueError(f"Experimento desconocido: {experimento!r}. Opciones: {EXPERIMENTOS}")
    faltan = [t for t in TAGS_OBLIGATORIOS if t not in tags]
    if faltan:
        raise ValueError(f"Faltan tags obligatorios: {faltan}. Se requieren {TAGS_OBLIGATORIOS}")

    configurar_mlflow()
    mlflow.set_experiment(experimento)
    tags_run = {**{k: str(v) for k, v in tags.items()}, "datos_sha256": hash_datos(), "git_commit": commit_actual()}
    with mlflow.start_run(run_name=nombre) as run:
        mlflow.set_tags(tags_run)
        mlflow.log_params({k: str(v) for k, v in params.items()})
        if por_fold is not None:
            mlflow.log_metric("rmsle_media", float(por_fold["rmsle"].mean()))
            mlflow.log_metric("rmsle_std", float(por_fold["rmsle"].std(ddof=1)))
            for k, v in enumerate(por_fold["rmsle"], start=1):
                mlflow.log_metric(f"rmsle_fold_{k}", float(v))
            for m in ("rmse", "mae", "r2"):
                mlflow.log_metric(f"{m}_media", float(por_fold[m].mean()))
        for k, v in (metricas or {}).items():
            mlflow.log_metric(k, float(v))
        for ruta in artefactos or []:
            mlflow.log_artifact(str(ruta))
        if modelo is not None:
            with tempfile.TemporaryDirectory() as tmp:
                destino = Path(tmp) / "modelo.joblib"
                joblib.dump(modelo, destino)
                mlflow.log_artifact(str(destino))
        return run.info.run_id


def adjuntar_artefacto(run_id: str, ruta) -> None:
    """Adjunta un archivo a una ejecución que ya existe (p. ej. el OOF a la ejecución de referencia)."""
    configurar_mlflow()
    mlflow.MlflowClient().log_artifact(run_id, str(ruta))


def buscar_ejecucion(nombre: str, experimento: str) -> str:
    """``run_id`` de la única ejecución activa con ese nombre en el experimento; ``LookupError`` si no hay exactamente una."""
    configurar_mlflow()
    cliente = mlflow.MlflowClient()
    exp = cliente.get_experiment_by_name(experimento)
    if exp is None:
        raise ValueError(f"Experimento desconocido: {experimento!r}")
    runs = cliente.search_runs([exp.experiment_id], filter_string=f"attributes.run_name = '{nombre}'")
    if len(runs) != 1:
        raise LookupError(f"Se esperaba 1 ejecución {nombre!r} en {experimento!r} y hay {len(runs)}")
    return runs[0].info.run_id
