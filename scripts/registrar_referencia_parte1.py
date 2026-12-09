"""Registra en MLflow el LightGBM final de la Parte I como ejecución de referencia (S5-T2).

Reconstruye el pipeline igual que ``notebooks/07_evaluacion_final_test.ipynb``, valida con
``get_cv(gap=24)`` sobre train y verifica el 0.3732 ± 0.0566 de la ficha 21 antes de registrar.
Uso (desde la raíz o desde ``notebooks/``): ``python scripts/registrar_referencia_parte1.py``
"""
import sys
import warnings
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
warnings.filterwarnings("ignore")

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.pipeline import Pipeline

from config.config import CONFIG, RANDOM_STATE
from src.data_loader import load_data, temporal_split, separar_xy
from src.features import build_preprocessor, agregar_lags
from src.evaluate import get_cv, validar_temporal
from src.tracking import registrar_ejecucion

MF = CONFIG["modelo_final"]
LAGS = MF["lags"]
GAP = CONFIG["lgbm"]["gap_con_lags"]
P_FINAL = {**CONFIG["lgbm"]["params_base"], **CONFIG["lgbm"]["params_tuneados"]}


def preparar_referencia(solo_train: bool = True):
    """Devuelve ``(pipe, X, y)``: pipeline del modelo final (como el notebook 07) y sus datos con target.

    Con ``solo_train=False`` los datos cubren todo el dataset (modelo de producción, ``scripts/entrenar_produccion.py``).
    """
    df_l = agregar_lags(load_data(), horas=MF["horas_lags"])
    train_l = temporal_split(df_l)[0] if solo_train else df_l
    X_tr, y_tr = separar_xy(train_l)
    pipe = Pipeline([("prep", build_preprocessor(lags=LAGS)), ("modelo", LGBMRegressor(**P_FINAL))])
    return pipe, X_tr, np.asarray(y_tr, float)


def main() -> str:
    pipe, X_tr, y_tr = preparar_referencia()
    por_fold, resumen = validar_temporal(pipe, X_tr, y_tr, "lgbm_final_parte1", cv=get_cv(gap=GAP))
    assert abs(resumen["rmsle_media"] - 0.3732) < 6e-4 and abs(resumen["rmsle_std"] - 0.0566) < 6e-4, \
        f"la validación no coincide con la ficha 21: {resumen['rmsle_media']:.4f} ± {resumen['rmsle_std']:.4f}"

    run_id = registrar_ejecucion(
        nombre="lgbm_final_parte1",
        experimento="parte2-validacion",
        tags={"tarea": "S5-T2", "ficha": "21", "modelo": "lgbm", "protocolo": f"get_cv(gap={GAP})"},
        params={**P_FINAL, "lags": ",".join(LAGS), "random_state": RANDOM_STATE, "log_target": True},
        por_fold=por_fold,
    )
    print(f"RMSLE {resumen['rmsle_media']:.4f} ± {resumen['rmsle_std']:.4f} | run_id: {run_id}")
    return run_id


if __name__ == "__main__":
    main()
