"""Error por día de horizonte (S6-T7): insumo de la banda de incertidumbre de «Próxima semana» y del simulador (S7-T4).

Método, sin usar el test (todas las fechas son <= 2012-06-30):
1. Se toman los 5 folds de ``get_cv(gap=24)`` sobre las filas de train con target (mismas filas que el OOF del protocolo).
2. Por fold se entrena el LightGBM de la Parte I (mismos parámetros que ``generar_oof_referencia.py``) solo con el train del fold.
   Es el «modelo de evaluación» de ese fold: no ha visto las horas de su validación.
3. En cada fold se toma cada lunes del periodo de validación cuya semana completa (lunes 00:00 a domingo 23:00) cae dentro de él.
   Se pronostican los 7 días encadenados con ``servicio.pronosticar_semana``: el día k usa como lags las predicciones de los
   días anteriores de la semana; el clima observado hace de pronóstico y el historial real llega hasta el domingo previo.
4. Por día de horizonte (1..7) se mide, sobre los días con al menos ``MIN_HORAS`` horas con registro:
   - RMSLE del día (media, p10, p90);
   - error relativo del total diario, ``|total predicho - total real| / total real`` (media, p10, p90) y su sesgo con signo
     (media de ``(predicho - real) / real``). Los totales usan solo las horas con registro.
Las semanas de un fold no se solapan; ``n_semanas`` del CSV indica cuántas entran por horizonte.

Salida: ``reports/app/error_horizonte.csv`` (7 filas). Uso: ``python scripts/error_horizonte.py``

Variante ``--todos`` (S7-T4, banda del simulador): igual, pero las semanas pueden empezar en CUALQUIER día de la semana (cada
día de la validación cuya ventana de 7 días cae completa dentro del fold), no solo en lunes. Los inicios se solapan, así que
``n_semanas`` cuenta ventanas, no semanas distintas. Salida: ``reports/app/error_horizonte_todos.csv``. Uso:
``python scripts/error_horizonte.py --todos``. No toca ``error_horizonte.csv``. Esta variante agrega ``err_firmado_p10`` y
``err_firmado_p90`` (S8-T4): percentiles del error firmado del total diario, ``real/predicho - 1``, con los que el simulador arma una
banda asimétrica (el modelo tiende a quedarse corto, así que la banda sube más de lo que baja).
"""
import sys
import warnings
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.base import clone

from config.config import CONFIG
from registrar_referencia_parte1 import preparar_referencia
from src import servicio
from src.evaluate import ajustar, get_cv

SALIDA = RAIZ / "reports" / "app" / "error_horizonte.csv"
SALIDA_TODOS = RAIZ / "reports" / "app" / "error_horizonte_todos.csv"
FECHA_LIMITE = pd.Timestamp("2012-06-30")  # último día de train: nada posterior se usa
MIN_HORAS = 12                              # horas con registro mínimas para contar un día
COLUMNAS = ["horizonte", "n_semanas", "rmsle_media", "rmsle_p10", "rmsle_p90",
            "err_total_media", "err_total_p10", "err_total_p90", "sesgo_total_medio"]
# Banda asimetrica del simulador (S8-T4): percentiles del error firmado del total diario, real/predicho - 1.
COLUMNAS_FIRMADO = ["err_firmado_p10", "err_firmado_p90"]
COLUMNAS_TODOS = COLUMNAS + COLUMNAS_FIRMADO


def lunes_de_validacion(val_inicio: pd.Timestamp, val_fin: pd.Timestamp) -> list:
    """Lunes cuya semana completa (lunes 00:00 a domingo 23:00) cae dentro de [val_inicio, val_fin]."""
    dias = pd.date_range(val_inicio.normalize(), val_fin.normalize(), freq="D")
    return [d for d in dias if d.dayofweek == 0 and d >= val_inicio and d + pd.Timedelta(days=7) - pd.Timedelta(hours=1) <= val_fin]


def inicios_de_validacion(val_inicio: pd.Timestamp, val_fin: pd.Timestamp) -> list:
    """Días (a las 00:00) desde los que una ventana de 7 días completa cae dentro de [val_inicio, val_fin], sea cual sea el día de la semana."""
    dias = pd.date_range(val_inicio.normalize(), val_fin.normalize(), freq="D")
    return [d for d in dias if d >= val_inicio and d + pd.Timedelta(days=7) - pd.Timedelta(hours=1) <= val_fin]


def semanas_validacion(X) -> list:
    """Lista de ``(fold, lunes)`` de los 5 folds de ``get_cv(gap=24)`` sobre ``X`` (índice horario de train)."""
    out = []
    for k, (_, i_va) in enumerate(get_cv(gap=CONFIG["lgbm"]["gap_con_lags"]).split(X), start=1):
        out += [(k, d) for d in lunes_de_validacion(X.index[i_va[0]], X.index[i_va[-1]])]
    return out


def medir_semana(predictor, lunes: pd.Timestamp) -> pd.DataFrame:
    """Pronostica la semana que empieza en ``lunes``; una fila por día: horizonte, rmsle, total real/predicho, horas con registro."""
    dias = [servicio.datos_dia(lunes + pd.Timedelta(days=k)) for k in range(7)]
    out = servicio.pronosticar_semana(predictor, lunes, [d["pronostico"] for d in dias], dias[0]["historial"], [d["feriado"] for d in dias])
    filas = []
    for k, d in enumerate(dias):
        pred = out.loc[out["dia_horizonte"] == k + 1, "prediccion"].to_numpy()
        real = d["real"].to_numpy(dtype=float)
        ok = ~np.isnan(real)
        rm = float(np.sqrt(np.mean((np.log1p(real[ok]) - np.log1p(pred[ok])) ** 2))) if ok.any() else np.nan
        filas.append({"horizonte": k + 1, "fecha": lunes + pd.Timedelta(days=k), "rmsle": rm, "horas_registro": int(ok.sum()),
                      "total_real": float(real[ok].sum()), "total_pred": float(pred[ok].sum())})
    return pd.DataFrame(filas)


def resumir(dias: pd.DataFrame, firmado: bool = False) -> pd.DataFrame:
    """Agrega las filas de ``medir_semana`` (de todas las semanas) por día de horizonte; ver el docstring del módulo.

    Con ``firmado=True`` agrega ``err_firmado_p10`` y ``err_firmado_p90``: percentiles 10 y 90 de ``real/predicho - 1`` del total diario
    (negativo si el modelo se pasó, positivo si se quedó corto). El simulador los usa como banda asimétrica.
    """
    d = dias[(dias["horas_registro"] >= MIN_HORAS) & (dias["total_real"] > 0)].copy()
    d["rel"] = (d["total_pred"] - d["total_real"]) / d["total_real"]
    filas = []
    for h, g in d.groupby("horizonte"):
        a = g["rel"].abs()
        filas.append({"horizonte": int(h), "n_semanas": len(g),
                      "rmsle_media": g["rmsle"].mean(), "rmsle_p10": g["rmsle"].quantile(0.1), "rmsle_p90": g["rmsle"].quantile(0.9),
                      "err_total_media": a.mean(), "err_total_p10": a.quantile(0.1), "err_total_p90": a.quantile(0.9),
                      "sesgo_total_medio": g["rel"].mean()})
        if firmado:
            f = g["total_real"] / g["total_pred"] - 1
            filas[-1].update({"err_firmado_p10": f.quantile(0.1), "err_firmado_p90": f.quantile(0.9)})
    return pd.DataFrame(filas, columns=COLUMNAS_TODOS if firmado else COLUMNAS)


def main(todos: bool = False) -> pd.DataFrame:
    """Con ``todos=False`` genera ``error_horizonte.csv`` (solo lunes); con ``todos=True``, ``error_horizonte_todos.csv`` (cualquier día)."""
    pipe, X_tr, y_tr = preparar_referencia()
    assert X_tr.index.max() <= FECHA_LIMITE + pd.Timedelta(hours=23), "train debe terminar el 2012-06-30"
    lags = CONFIG["modelo_final"]["lags"]
    partes = []
    for k, (i_tr, i_va) in enumerate(get_cv(gap=CONFIG["lgbm"]["gap_con_lags"]).split(X_tr), start=1):
        modelo = ajustar(clone(pipe), X_tr.iloc[i_tr], y_tr[i_tr], True)
        predictor = servicio.PredictorLGBM({"pipeline": modelo, "log_target": True, "lags": lags}, "evaluacion")
        buscar = inicios_de_validacion if todos else lunes_de_validacion
        lunes = buscar(X_tr.index[i_va[0]], X_tr.index[i_va[-1]])
        for d in lunes:
            assert d + pd.Timedelta(days=6) <= FECHA_LIMITE
            partes.append(medir_semana(predictor, d).assign(fold=k, lunes=d))
        print(f"fold {k}: {len(lunes)} semanas ({X_tr.index[i_va[0]].date()} a {X_tr.index[i_va[-1]].date()})")
    res = resumir(pd.concat(partes, ignore_index=True), firmado=todos)
    salida = SALIDA_TODOS if todos else SALIDA
    salida.parent.mkdir(parents=True, exist_ok=True)
    res.round(5).to_csv(salida, index=False)
    print(res.round(4).to_string(index=False))
    return res


if __name__ == "__main__":
    main(todos="--todos" in sys.argv[1:])
