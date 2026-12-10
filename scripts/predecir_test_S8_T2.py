"""S8-T2: UNICA pasada de predicciones sobre el test (jul-dic 2012) del candidato congelado (ficha 34).

Orden (protocolo de honestidad, no negociable):
  1. Antes de calcular cualquier metrica del candidato: reproducir el 0.3505 de la Parte I con ``models/lgbm_final.joblib``
     y el procedimiento de la Parte I (notebook 07: lags de la serie real con ``agregar_lags``, 4 376 horas con registro).
     Si no da 0.3505 (+-0.0005) el script se detiene sin predecir con el candidato.
  2. Predecir, dia por dia, con el historial real anterior a cada dia (pronostico emitido a las 00:00; el clima observado hace
     de pronostico, igual que en toda la Parte II): ``lgbm_semillas`` y el ensamble C (``lgbm_semillas + chronos2 + tcn``,
     pesos 1/3 en log, respaldo ``lgbm_sin_lags`` en las horas sin ningun lag). Los componentes ``chronos2`` y ``tcn`` se
     capturan en la misma pasada (sin respaldo) solo como descripcion.
  3. Guardar todo en ``reports/parte2/S8-T2_predicciones_test.csv``. Desde ese archivo se calcula TODO lo demas.

No reentrena nada ni cambia pesos, semillas, hiperparametros, respaldo ni preprocesamiento. Si el archivo ya existe se niega a
repetir la pasada (``--forzar`` solo para recuperarse de un error tecnico, sin cambiar el modelo).

Uso: python scripts/predecir_test_S8_T2.py
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from config.config import CONFIG  # noqa: E402
from src import predict, servicio  # noqa: E402
from src.data_loader import load_data, separar_xy, temporal_split  # noqa: E402
from src.evaluate import calcular_metricas, predecir_bicis  # noqa: E402
from src.features import agregar_lags  # noqa: E402

SALIDA = RAIZ / "reports" / "parte2" / "S8-T2_predicciones_test.csv"
PARTE1 = 0.3505
TOL = 0.0005


def reproducir_parte1() -> tuple:
    """Procedimiento del notebook 07 (Parte I): devuelve ``(metricas, pred_lgbm indexada por hora, y_true)``."""
    MF = CONFIG["modelo_final"]
    df = load_data()
    df_l = agregar_lags(df, horas=MF["horas_lags"])
    _, test_l = temporal_split(df_l)
    X_te, y_te = separar_xy(test_l)
    paquete = predict.cargar_modelo()
    pred = predecir_bicis(paquete["pipeline"], X_te, paquete["log_target"])
    return calcular_metricas(np.asarray(y_te, float), pred), pd.Series(pred, index=X_te.index), pd.Series(np.asarray(y_te, float), index=X_te.index)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forzar", action="store_true", help="solo para recuperarse de un error tecnico (no cambia el modelo)")
    args = ap.parse_args()
    if SALIDA.exists() and not args.forzar:
        print(f"{SALIDA} ya existe: la evaluacion final se hace una sola vez. No se repite.")
        return 2

    warnings.filterwarnings("ignore")
    # ---- 1) Control de reproduccion de la Parte I, ANTES de cualquier metrica del candidato
    met1, pred_lgbm, y_true = reproducir_parte1()
    print(f"[control] Parte I reproducida: RMSLE {met1['rmsle']:.4f} | RMSE {met1['rmse']:.2f} | MAE {met1['mae']:.2f} | R2 {met1['r2']:.4f} "
          f"({len(y_true)} horas)")
    if abs(met1["rmsle"] - PARTE1) > TOL:
        print(f"[control] FALLA: se esperaba {PARTE1} +- {TOL}. El procedimiento no es el mismo; no se evalua el candidato.")
        return 1
    print("[control] OK: el procedimiento reproduce la Parte I.")

    # ---- 2) Una sola pasada, dia por dia
    ens = servicio.cargar_predictor("ensamble", "evaluacion")
    semillas = servicio.cargar_predictor("lgbm_semillas", "evaluacion")
    lgbm_srv = servicio.cargar_predictor("lgbm", "evaluacion")
    capturas = {}
    for nombre, comp in ens.componentes.items():       # captura la salida cruda (sin respaldo) de cada componente del ensamble
        original = comp._base

        def envoltura(fecha, pronostico, historial_cnt, feriado=False, _n=nombre, _o=original):
            out = _o(fecha, pronostico, historial_cnt, feriado)
            capturas[(_n, pd.Timestamp(fecha).normalize())] = out["prediccion"].to_numpy(dtype=float).copy()
            return out
        comp._base = envoltura

    dias = pd.date_range(CONFIG["primera_hora_test"], CONFIG["fecha_fin"], freq="D").normalize()
    filas = []
    t0 = time.perf_counter()
    for i, dia in enumerate(dias, start=1):
        d = servicio.datos_dia(dia)
        real = d["real"]
        horas = real.index
        e = ens.predecir_dia(dia, d["pronostico"], d["historial"], d["feriado"])
        s = semillas.predecir_dia(dia, d["pronostico"], d["historial"], d["feriado"])
        lg = lgbm_srv.predecir_dia(dia, d["pronostico"], d["historial"], d["feriado"])
        lgb_base = lgbm_srv._base(dia, d["pronostico"], d["historial"], d["feriado"])
        fila = pd.DataFrame({
            "fecha_hora": horas, "y_true": real.to_numpy(dtype=float),
            "pred_lgbm_servicio": lgb_base["prediccion"].to_numpy(),
            "pred_lgbm_respaldo": lg["prediccion"].to_numpy(),
            "pred_lgbm_semillas": s["prediccion"].to_numpy(),
            "pred_ensamble": e["prediccion"].to_numpy(),
            "pred_chronos2": capturas.get(("chronos2", dia), np.full(24, np.nan)),
            "pred_tcn": capturas.get(("tcn", dia), np.full(24, np.nan)),
            "pred_lgbm_semillas_sin_respaldo": capturas.get(("lgbm_semillas", dia), np.full(24, np.nan)),
            "respaldo": e["respaldo"].to_numpy(dtype=bool),
            "lags_faltantes": e["lags_faltantes"].to_numpy(),
        })
        filas.append(fila)
        if i % 20 == 0 or i == len(dias):
            print(f"  dia {i}/{len(dias)} ({dia.date()}) {time.perf_counter() - t0:.0f} s", flush=True)

    todo = pd.concat(filas, ignore_index=True)
    todo = todo[todo["y_true"].notna()].reset_index(drop=True)          # solo horas con registro (4 376), como la Parte I
    todo["fecha_hora"] = pd.to_datetime(todo["fecha_hora"])
    # pred_lgbm = la de la Parte I (vectorizada, sin respaldo); se alinea por hora
    todo["pred_lgbm"] = pred_lgbm.reindex(todo["fecha_hora"]).to_numpy()
    assert len(todo) == len(y_true) == 4376, f"se esperaban 4 376 horas y hay {len(todo)}"
    assert np.allclose(todo["y_true"].to_numpy(), y_true.reindex(todo["fecha_hora"]).to_numpy())
    assert todo["pred_lgbm"].notna().all() and todo["pred_lgbm_semillas"].notna().all() and todo["pred_ensamble"].notna().all()
    cols = ["fecha_hora", "y_true", "pred_lgbm", "pred_lgbm_semillas", "pred_ensamble", "respaldo",
            "pred_lgbm_servicio", "pred_lgbm_respaldo", "pred_lgbm_semillas_sin_respaldo", "pred_chronos2", "pred_tcn", "lags_faltantes"]
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    out = todo[cols].copy()
    out["fecha_hora"] = out["fecha_hora"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    out.to_csv(SALIDA, index=False)
    print(f"Guardado {SALIDA.relative_to(RAIZ)} ({len(out)} filas) en {time.perf_counter() - t0:.0f} s. Analisis: notebooks/16_evaluacion_final_parte2.ipynb")
    return 0


if __name__ == "__main__":
    sys.exit(main())
