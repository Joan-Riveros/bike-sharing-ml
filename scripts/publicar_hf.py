"""Publica en Hugging Face el model repo y el Space de la demo (S5-T7). Lo ejecuta el PO, no un agente.

    hf auth login                                   (una vez; este script nunca lee ni imprime tokens)
    python scripts/publicar_hf.py modelos [--dry-run]
    python scripts/publicar_hf.py space   [--dry-run] [--salida CARPETA]

Los repos se crean **privados** si no existen. Con ``--dry-run`` no se conecta a Hugging Face: ``modelos`` lista lo que
subiría y ``space`` arma la carpeta del Space (por defecto en una carpeta temporal fuera del repo) y la deja para revisarla.
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
CUENTA = "JoanRiveros"
MODEL_REPO = f"{CUENTA}/bike-sharing-demand-modelos"
SPACE_REPO = f"{CUENTA}/bike-sharing-demand"
MODELOS = {RAIZ / "models" / "lgbm_final.joblib": "lgbm_final.joblib", RAIZ / "models" / "prod" / "lgbm.joblib": "prod/lgbm.joblib",
           # S6-T7b: componentes de evaluación del ensamble, GRU y respaldo sin lags (Chronos-2 no se sube: se descarga de amazon/chronos-2)
           RAIZ / "models" / "lgbm_semillas.joblib": "lgbm_semillas.joblib",
           RAIZ / "models" / "dl" / "tcn.pt": "dl/tcn.pt",
           RAIZ / "models" / "dl" / "gru_embeddings.pt": "dl/gru_embeddings.pt",
           RAIZ / "models" / "lgbm_sin_lags.joblib": "lgbm_sin_lags.joblib",
           RAIZ / "models" / "prod" / "lgbm_sin_lags.joblib": "prod/lgbm_sin_lags.joblib"}
CARPETAS_SPACE = ["app", "src", "config"]
IGNORAR = shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints")

CITA = ("Fanaee-T, H. y Gama, J. (2013). *Event labeling combining ensemble detectors and background knowledge*. "
        "Progress in Artificial Intelligence, pp. 1-15. doi:10.1007/s13748-013-0040-3")

MODEL_CARD = f"""---
library_name: lightgbm
tags:
  - tabular-regression
  - time-series
  - bike-sharing
---
# Demanda horaria de bicicletas compartidas: modelos LightGBM

Modelos del proyecto *Bike Sharing Demand* (Capital Bikeshare, Washington D. C., 2011-2012). Predicen la demanda total
por hora de la ciudad para el día siguiente (24 h, pronóstico emitido a las 00:00), con clima y calendario del día y
la demanda de hace 24, 168 y 336 horas. El objetivo se modela en escala `log1p`.

| Archivo | Uso | Entrenado con |
| :--- | :--- | :--- |
| `lgbm_final.joblib` | Evaluación | 2011-01-01 a 2012-06-30 |
| `prod/lgbm.joblib` | Producción (simulador) | 2011-01-01 a 2012-12-31 |
| `lgbm_semillas.joblib` | Evaluación (componente del ensamble) | 2011-01-01 a 2012-06-30 |
| `dl/tcn.pt` | Evaluación (componente del ensamble, 3 semillas) | 2011-01-01 a 2012-06-30 |
| `dl/gru_embeddings.pt` | Evaluación (GRU, 1 semilla) | 2011-01-01 a 2012-06-30 |
| `lgbm_sin_lags.joblib`, `prod/lgbm_sin_lags.joblib` | Respaldo cuando faltan todos los lags (evaluación y producción) | hasta 2012-06-30 y 2012-12-31 |

El ensamble (`src/predictores.py`) promedia en escala log `lgbm_semillas`, `tcn` y Chronos-2 (`amazon/chronos-2`, sin reentrenar; se
descarga de su propio repo en Hugging Face).

## Datos y protocolo
UCI *Bike Sharing Dataset* (`hour.csv`). Validación temporal expansiva (`TimeSeriesSplit`, 5 folds, brecha de 24 h) sobre
el train.

## Métricas (RMSLE)
- Validación: **0.3732 ± 0.0566** (media y desviación entre folds).
- Test (julio a diciembre de 2012, evaluado una vez): **0.3505**.

## Limitaciones
- Demanda total de la ciudad, no por estación.
- Entrenado con 2011-2012: para 2013 se usa `yr = 1` como aproximación y el nivel de demanda real puede ser distinto.
- Eventos extremos (por ejemplo el huracán Sandy, 29/10/2012) no están bien cubiertos.
- Esta ficha es mínima; se completará en la tarea S8-T3.

## Cita
{CITA}
"""

SPACE_README = f"""---
title: Demanda de bicicletas compartidas
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: "3.13"
pinned: false
short_description: Pronóstico horario de la demanda de bicicletas (demo)
---
# Demanda horaria de bicicletas compartidas

Demo del proyecto *Bike Sharing Demand*: reproduce días reales del segundo semestre de 2012 con un modelo LightGBM
entrenado hasta el 30/06/2012 y permite cambiar el clima para ver el efecto sobre la demanda. La demanda es el total de la
ciudad (no por estación).

Los modelos se descargan del model repo `{MODEL_REPO}`; si es privado, el Space necesita el secreto `HF_TOKEN`.

## Datos y licencia
Datos: UCI *Bike Sharing Dataset* (`data/raw/hour.csv`). El `Readme.txt` del dataset exige citar:

{CITA}

La licencia del dataset en UCI está pendiente de confirmar por el equipo antes de hacer público el Space (plan de la Parte II, §3.5).
"""

ADAPTADOR = '''"""Punto de entrada del Space: lanza la app de app/app.py."""
from app.app import demo

if __name__ == "__main__":
    demo.launch()
'''


def armar_space(destino: Path) -> list:
    """Arma el contenido del Space en ``destino`` (vacío) y devuelve la lista de ``(ruta relativa, bytes)``."""
    for carpeta in CARPETAS_SPACE:
        shutil.copytree(RAIZ / carpeta, destino / carpeta, ignore=IGNORAR)
    (destino / "data" / "raw").mkdir(parents=True)
    for nombre in ("hour.csv", "Readme.txt"):
        shutil.copy2(RAIZ / "data" / "raw" / nombre, destino / "data" / "raw" / nombre)
    (destino / "reports" / "monitoreo").mkdir(parents=True)  # salidas precalculadas de la pestaña «Monitoreo»
    for csv in sorted((RAIZ / "reports" / "monitoreo").glob("*.csv")):
        shutil.copy2(csv, destino / "reports" / "monitoreo" / csv.name)
    (destino / "reports" / "app").mkdir(parents=True)  # tabla diaria de la pestaña «Días parecidos»
    for csv in sorted((RAIZ / "reports" / "app").glob("*.csv")):
        shutil.copy2(csv, destino / "reports" / "app" / csv.name)
    shutil.copy2(RAIZ / "requirements-space.txt", destino / "requirements.txt")
    (destino / "app.py").write_text(ADAPTADOR, encoding="utf-8")
    (destino / "README.md").write_text(SPACE_README, encoding="utf-8")
    return sorted((p.relative_to(destino).as_posix(), p.stat().st_size) for p in destino.rglob("*") if p.is_file())


def publicar_modelos(dry_run: bool) -> None:
    faltan = [str(r) for r in MODELOS if not r.exists()]
    if faltan:
        sys.exit(f"Faltan modelos locales: {faltan}. Genere el de evaluación con el notebook 07, el de producción con scripts/entrenar_produccion.py y el resto con scripts/entrenar_componentes.py.")
    print(f"Model repo: {MODEL_REPO} (privado si se crea)")
    for ruta, destino in MODELOS.items():
        print(f"  {destino}  <-  {ruta.relative_to(RAIZ)} ({ruta.stat().st_size / 1e6:.2f} MB)")
    print(f"  README.md (model card, {len(MODEL_CARD)} caracteres)")
    if dry_run:
        print("--dry-run: no se conectó a Hugging Face.")
        return
    from huggingface_hub import HfApi
    api = HfApi()  # usa la sesión iniciada con `hf auth login`
    api.create_repo(MODEL_REPO, repo_type="model", private=True, exist_ok=True)
    for ruta, destino in MODELOS.items():
        api.upload_file(path_or_fileobj=str(ruta), path_in_repo=destino, repo_id=MODEL_REPO, repo_type="model")
    api.upload_file(path_or_fileobj=MODEL_CARD.encode("utf-8"), path_in_repo="README.md", repo_id=MODEL_REPO, repo_type="model")
    print(f"Listo: https://huggingface.co/{MODEL_REPO}")


def publicar_space(dry_run: bool, salida) -> None:
    propia = salida is None
    destino = Path(tempfile.mkdtemp(prefix="space_bike_")) if propia else Path(salida)
    if not propia:
        if destino.exists() and any(destino.iterdir()):
            sys.exit(f"{destino} no está vacía.")
        destino.mkdir(parents=True, exist_ok=True)
    if RAIZ in destino.resolve().parents or destino.resolve() == RAIZ:
        sys.exit("La carpeta del Space debe estar fuera del repositorio.")
    archivos = armar_space(destino)
    total = sum(t for _, t in archivos)
    print(f"Space: {SPACE_REPO} (privado, SDK Gradio, si se crea). Carpeta armada: {destino}")
    for ruta, tam in archivos:
        print(f"  {ruta} ({tam / 1e3:.1f} KB)")
    print(f"{len(archivos)} archivos, {total / 1e6:.2f} MB")
    if dry_run:
        print("--dry-run: no se conectó a Hugging Face; la carpeta queda para revisarla (bórrela al terminar).")
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(SPACE_REPO, repo_type="space", space_sdk="gradio", private=True, exist_ok=True)
        api.upload_folder(folder_path=str(destino), repo_id=SPACE_REPO, repo_type="space")
        print(f"Listo: https://huggingface.co/spaces/{SPACE_REPO}")
    finally:
        if propia:
            shutil.rmtree(destino, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("modelos", help="crea el model repo y sube los modelos con su model card")
    s = sub.add_parser("space", help="arma el Space y lo sube")
    s.add_argument("--salida", help="carpeta vacía (fuera del repo) donde armar el Space; por defecto una temporal")
    for p in (m, s):
        p.add_argument("--dry-run", action="store_true", help="no se conecta a Hugging Face")
    a = ap.parse_args()
    publicar_modelos(a.dry_run) if a.cmd == "modelos" else publicar_space(a.dry_run, a.salida)


if __name__ == "__main__":
    main()
