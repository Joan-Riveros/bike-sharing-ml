"""Entrena los modelos de evaluación (y el respaldo de producción) que usa el servicio en S6-T7b. No registra nada en MLflow.

Todo con train hasta 2012-06-30, el mismo corte que ``models/lgbm_final.joblib``; ``models/`` está fuera de Git.

  lgbm_semillas   5 LightGBM (semillas 1 a 5, subsample 0.8; ficha 25)        -> models/lgbm_semillas.joblib
  tcn             TCN de S6-T3, 3 semillas, early stopping con el último 10 %  -> models/dl/tcn.pt
  gru             GRU ``gru_con_yr`` (ficha 27): se reutiliza models/dl/gru_embeddings.pt si su configuración coincide
                  (semilla 1, hasta 2012-06-30); si no, se entrena 1 semilla.
  sin_lags        LightGBM sin lags (ficha 7 / S7-T1), evaluación y producción  -> models/lgbm_sin_lags.joblib, models/prod/lgbm_sin_lags.joblib

Chronos-2 no se entrena (se descarga de Hugging Face). No calcula ninguna métrica: la validación de estos modelos está en reports/oof/.
Uso (desde la raíz): ``python scripts/entrenar_componentes.py [--solo lgbm_semillas tcn gru sin_lags] [--forzar]``
(``--forzar`` hace que la GRU se reentrene aunque ``gru_embeddings.pt`` sirva; los demás componentes siempre se reentrenan.)
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import joblib
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from config.config import CONFIG
from registrar_referencia_parte1 import preparar_referencia, MF, LAGS, P_FINAL
from src import predictores
from src.evaluate import ajustar
from src.features import build_preprocessor

SEMILLAS_LGBM = (1, 2, 3, 4, 5)
SEMILLAS_RED = (1, 2, 3)
RUTA_INFO = CONFIG["dir_reports"] / "parte2" / "S6-T7b_componentes.json"


def _entrenado(X) -> dict:
    return {"desde": str(X.index.min()), "hasta": str(X.index.max()), "filas": int(len(X))}


def entrenar_lgbm_semillas() -> Path:
    pipe, X, y = preparar_referencia(solo_train=True)
    pipes = []
    for s in SEMILLAS_LGBM:
        p = clone(pipe).set_params(modelo__random_state=s, modelo__subsample=0.8, modelo__subsample_freq=1, modelo__n_jobs=4)
        pipes.append(ajustar(p, X, y, log_target=True))
    paquete = {"pipelines": pipes, "log_target": True, "lags": LAGS, "params": {**P_FINAL, "subsample": 0.8, "subsample_freq": 1},
               "semillas": list(SEMILLAS_LGBM), "combinacion": "promedio en escala log", "entrenado_con": _entrenado(X),
               "horizonte": MF["horizonte"], "uso": "evaluacion"}
    ruta = predictores.RUTAS["lgbm_semillas"]["evaluacion"]
    joblib.dump(paquete, ruta)
    return ruta


def entrenar_sin_lags(produccion: bool) -> Path:
    _, X, y = preparar_referencia(solo_train=not produccion)
    pipe = Pipeline([("prep", build_preprocessor(lags=())), ("modelo", LGBMRegressor(**P_FINAL))])
    ajustar(pipe, X, y, log_target=True)
    uso = "produccion" if produccion else "evaluacion"
    paquete = {"pipeline": pipe, "log_target": True, "lags": [], "params": P_FINAL, "entrenado_con": _entrenado(X),
               "horizonte": MF["horizonte"], "uso": uso}
    ruta = predictores.RUTAS["lgbm_sin_lags"][uso]
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paquete, ruta)
    return ruta


def entrenar_tcn() -> Path:
    from src.dl import inferencia
    inferencia.entrenar_tcn_completa(SEMILLAS_RED, verbose=False)
    return inferencia.RUTA_TCN


def preparar_gru(forzar: bool) -> tuple:
    """Reutiliza ``gru_embeddings.pt`` si es la ``gru_con_yr`` hasta 2012-06-30; si no (o con ``--forzar``) entrena 1 semilla."""
    from src.dl import embeddings as em, inferencia
    ok, motivo = inferencia.gru_reutilizable()
    if ok and not forzar:
        print(f"  gru: se reutiliza {inferencia.RUTA_GRU.relative_to(RAIZ)} ({motivo})")
        return inferencia.RUTA_GRU, "reutilizada"
    print(f"  gru: se entrena 1 semilla ({'--forzar' if ok else motivo})")
    em.entrenar_gru_completa(semilla=1)
    return inferencia.RUTA_GRU, "entrenada"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--solo", nargs="+", choices=["lgbm_semillas", "tcn", "gru", "sin_lags"], help="componentes a generar (por defecto todos)")
    ap.add_argument("--forzar", action="store_true", help="reentrena la GRU aunque gru_embeddings.pt sirva")
    args = ap.parse_args()
    quiero = set(args.solo or ["lgbm_semillas", "tcn", "gru", "sin_lags"])
    info = json.loads(RUTA_INFO.read_text(encoding="utf-8")) if RUTA_INFO.exists() else {}
    tareas = {"lgbm_semillas": [("lgbm_semillas", entrenar_lgbm_semillas)],
              "tcn": [("tcn", entrenar_tcn)],
              "sin_lags": [("lgbm_sin_lags_evaluacion", lambda: entrenar_sin_lags(False)),
                           ("lgbm_sin_lags_produccion", lambda: entrenar_sin_lags(True))]}
    for grupo, lista in tareas.items():
        if grupo not in quiero:
            continue
        for nombre, f in lista:
            t0 = time.perf_counter()
            print(f"== {nombre}", flush=True)
            ruta = f()
            seg = time.perf_counter() - t0
            info[nombre] = {"ruta": ruta.relative_to(RAIZ).as_posix(), "mb": round(ruta.stat().st_size / 1e6, 3), "segundos": round(seg, 1)}
            print(f"  {info[nombre]['ruta']} ({info[nombre]['mb']} MB, {seg:.0f} s)", flush=True)
    if "gru" in quiero:
        t0 = time.perf_counter()
        print("== gru", flush=True)
        ruta, estado = preparar_gru(args.forzar)
        info["gru"] = {"ruta": ruta.relative_to(RAIZ).as_posix(), "mb": round(ruta.stat().st_size / 1e6, 3), "estado": estado,
                       "segundos": round(time.perf_counter() - t0, 1)}
    RUTA_INFO.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(RUTA_INFO.relative_to(RAIZ))


if __name__ == "__main__":
    main()
