"""Entrena el modelo de producción (S5-T6): misma configuración que el modelo final, con TODO el dataset.

Guarda ``models/prod/lgbm.joblib`` (mismo formato de paquete que ``lgbm_final.joblib``) y lo registra en MLflow
(experimento ``parte2-produccion``, ejecución ``lgbm_produccion``), sin métricas: no hay datos fuera de muestra.
Uso (desde la raíz o desde ``notebooks/``): ``python scripts/entrenar_produccion.py``
Con ``--sin-mlflow`` solo guarda el joblib (para el CI, que no tiene la base de MLflow).
"""
import argparse
import sys
import warnings
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import joblib

from config.config import RANDOM_STATE
from registrar_referencia_parte1 import preparar_referencia, MF, LAGS, P_FINAL
from src.evaluate import ajustar
from src.servicio import RUTAS_MODELO


def main(sin_mlflow: bool = False) -> str:
    pipe, X, y = preparar_referencia(solo_train=False)
    ajustar(pipe, X, y, log_target=True)
    entrenado = {"desde": str(X.index.min()), "hasta": str(X.index.max()), "filas": int(len(X))}
    paquete = {"pipeline": pipe, "log_target": True, "lags": LAGS, "params": P_FINAL, "entrenado_con": entrenado,
               "horizonte": MF["horizonte"], "uso": "produccion"}
    ruta = RUTAS_MODELO["produccion"]
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paquete, ruta)
    if sin_mlflow:
        print(f"Guardado {ruta.relative_to(RAIZ)} ({ruta.stat().st_size / 1e6:.2f} MB) | {entrenado['filas']} filas "
              f"{entrenado['desde']} a {entrenado['hasta']} | sin MLflow")
        return ""
    from src.tracking import registrar_ejecucion  # import tardío: --sin-mlflow no toca la base de MLflow
    run_id = registrar_ejecucion(
        nombre="lgbm_produccion", experimento="parte2-produccion",
        tags={"tarea": "S5-T6", "ficha": "ninguna", "modelo": "lgbm", "protocolo": "entrenado con todo el dataset"},
        params={**P_FINAL, "lags": ",".join(LAGS), "random_state": RANDOM_STATE, "log_target": True,
                "desde": entrenado["desde"], "hasta": entrenado["hasta"], "filas": entrenado["filas"]},
        modelo=paquete,
    )
    print(f"Guardado {ruta.relative_to(RAIZ)} ({ruta.stat().st_size / 1e6:.2f} MB) | {entrenado['filas']} filas "
          f"{entrenado['desde']} a {entrenado['hasta']} | run_id: {run_id}")
    return run_id


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sin-mlflow", action="store_true", help="solo guarda el joblib, sin registrar en MLflow")
    main(ap.parse_args().sin_mlflow)
