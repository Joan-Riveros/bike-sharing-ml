"""Genera los OOF y tablas de S7-T1 (días análogos, ficha 32). No registra nada en MLflow.

Escribe ``reports/oof/analogos_autoencoder.csv``, ``analogos_calendario.csv`` y ``lgbm_sin_lags.csv`` (regenerado con el
código de la Parte I), ``reports/parte2/S7-T1_params.json`` y ``reports/app/analogos.csv`` (modo «parecidos en condiciones» de S7-T2).
Uso: ``python scripts/generar_oof_analogos.py``
"""
import json
import sys
import warnings
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
warnings.filterwarnings("ignore")

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.pipeline import Pipeline

from config.config import CONFIG
from src import analogos as an
from src.data_loader import load_data, separar_xy, temporal_split
from src.dl import datos as dd
from src.evaluate import guardar_oof, metricas_oof, predicciones_oof
from src.features import agregar_lags, build_preprocessor

K = an.K_DEFECTO
NIVEL = "nivel_corte"
VARIANTES = ("ninguno", "nivel_corte", "nivel_reciente")


def rm(o):
    m = metricas_oof(o)["rmsle"]
    return {"folds": [round(float(v), 4) for v in m], "media": round(float(m.mean()), 4), "std": round(float(m.std(ddof=1)), 4)}


def main() -> None:
    X, y = separar_xy(temporal_split(agregar_lags(load_data(), horas=(24, 168, 336)))[0])
    y = np.asarray(y, float)
    P = {**CONFIG["lgbm"]["params_base"], **CONFIG["lgbm"]["params_tuneados"]}
    pipe = Pipeline([("prep", build_preprocessor(lags=())), ("modelo", LGBMRegressor(**P))])
    o_lgb = predicciones_oof(pipe, X, y, "lgbm_sin_lags")
    guardar_oof(o_lgb, X, y)
    res = {"lgbm_sin_lags": rm(o_lgb), "variantes": {}, "k": {}, "semillas_autoencoder": {}}
    vf = {}
    for rep in an.REPRESENTACIONES:
        vf[rep] = an.vectores_por_fold(rep, X, y, 1, True)             # sin historial: escenario sin lags
        for niv in VARIANTES:
            res["variantes"][f"{rep}|sin_historial|{niv}"] = rm(an.oof_analogos(vf[rep], X, y, rep, K, niv))
    vfh = an.vectores_por_fold("autoencoder", X, y, 1, False)           # referencia: vector con historial (no es sin lags)
    for niv in VARIANTES:
        res["variantes"][f"autoencoder|con_historial|{niv}"] = rm(an.oof_analogos(vfh, X, y, "autoencoder", K, niv))
    for k in (5, 7, 10):
        for rep in an.REPRESENTACIONES:
            res["k"][f"{rep}|{k}"] = rm(an.oof_analogos(vf[rep], X, y, rep, k, NIVEL))
    for s in (2, 3):
        res["semillas_autoencoder"][str(s)] = rm(an.oof_analogos(an.vectores_por_fold("autoencoder", X, y, s, True), X, y, "autoencoder", K, NIVEL))
    res["semillas_autoencoder"]["1"] = res["variantes"][f"autoencoder|sin_historial|{NIVEL}"]
    for rep in an.REPRESENTACIONES:
        o = an.oof_analogos(vf[rep], X, y, f"analogos_{rep}", K, NIVEL)
        guardar_oof(o, X, y)
        res[f"analogos_{rep}"] = rm(o)
    # variante de reescalado: la de mejor media promedio entre representaciones (solo validación)
    prom = {n: np.mean([res["variantes"][f"{r}|sin_historial|{n}"]["media"] for r in an.REPRESENTACIONES]) for n in ("ninguno", "nivel_corte")}
    res["reescalado_media_entre_representaciones"] = {k: round(float(v), 4) for k, v in prom.items()}
    res["reescalado_elegido"] = min(prom, key=prom.get)
    assert res["reescalado_elegido"] == NIVEL, "cambiar NIVEL del script: la validación prefiere otra variante"
    res["params"] = {"k": K, "metrica": "coseno", "reescalado": NIVEL, "representaciones": list(an.REPRESENTACIONES),
                     "autoencoder_semilla": 1, "autoencoder_sin_historial": True, "min_horas_dia_candidato": an.MIN_HORAS_DIA,
                     "dias_incompletos_excluidos": an.DIAS_INCOMPLETOS, "protocolo": "get_cv(gap=24)"}
    (CONFIG["dir_reports"] / "parte2" / "S7-T1_params.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

    cnt = dd.tabla_horaria()["cnt"]
    tabla = an.tabla_analogos(an.cargar_vectores("calendario"), cnt, 5)
    (CONFIG["dir_reports"] / "app").mkdir(exist_ok=True)
    tabla.to_csv(CONFIG["dir_reports"] / "app" / "analogos.csv", index=False)
    print(json.dumps({k: v for k, v in res.items() if k != "params"}, indent=1, ensure_ascii=False))
    print("analogos.csv:", tabla.shape, "dias:", tabla["fecha"].nunique())


if __name__ == "__main__":
    main()
