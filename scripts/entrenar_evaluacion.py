"""Entrena el modelo de evaluación (S5-T4): el LightGBM final de la Parte I, solo con train (hasta 2012-06-30).

Reproduce ``models/lgbm_final.joblib`` que genera ``notebooks/07_evaluacion_final_test.ipynb``, con el mismo
formato de paquete (``pipeline``, ``log_target``, ``lags``, ``params``, ``entrenado_con``, ``validacion_rmsle``
opcional y ``horizonte``). No registra nada en MLflow; sirve para que el CI regenere el modelo sin el notebook.

Uso (desde la raíz o desde ``notebooks/``):
    python scripts/entrenar_evaluacion.py                # entrena y guarda en models/lgbm_final.joblib
    python scripts/entrenar_evaluacion.py --validar      # además calcula el RMSLE de validación (get_cv, gap=24)
    python scripts/entrenar_evaluacion.py --salida RUTA  # guarda en otra ruta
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
from sklearn.base import clone

from registrar_referencia_parte1 import preparar_referencia, MF, LAGS, P_FINAL, GAP
from src.evaluate import ajustar, get_cv, validar_temporal


def main(salida=None, validar: bool = False) -> Path:
    ruta = Path(MF["ruta"] if salida is None else salida)
    pipe, X, y = preparar_referencia(solo_train=True)
    paquete_val = {}
    if validar:
        _, resumen = validar_temporal(clone(pipe), X, y, "lgbm_final (validación)", cv=get_cv(gap=GAP))
        paquete_val = {"validacion_rmsle": {"media": resumen["rmsle_media"], "std": resumen["rmsle_std"]}}
    ajustar(pipe, X, y, log_target=True)
    entrenado = {"desde": str(X.index.min()), "hasta": str(X.index.max()), "filas": int(len(X))}
    paquete = {"pipeline": pipe, "log_target": True, "lags": LAGS, "params": P_FINAL, "entrenado_con": entrenado,
               **paquete_val, "horizonte": MF["horizonte"]}
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paquete, ruta)
    print(f"Guardado {ruta} ({ruta.stat().st_size / 1e6:.2f} MB) | {entrenado['filas']} filas "
          f"{entrenado['desde']} a {entrenado['hasta']}")
    return ruta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--salida", default=None, help="ruta del joblib (por defecto models/lgbm_final.joblib)")
    ap.add_argument("--validar", action="store_true", help="calcula y guarda el RMSLE de validación temporal")
    args = ap.parse_args()
    main(args.salida, args.validar)
