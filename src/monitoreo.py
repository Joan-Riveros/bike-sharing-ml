"""Monitoreo y política de actualización (plan de la Parte II, S7-T3).

Funciones puras y testeables para simular la operación día por día sobre el test (jul-dic 2012):
métricas diarias, PSI de la demanda y de ``lag_24``, alarmas y reentrenamiento mensual.

El test se usa **solo para simular operación** (plan §2.3): nada de aquí elige modelos ni hiperparámetros.

    from src import monitoreo, servicio
    pred = servicio.cargar_predictor("lgbm", "evaluacion")
    diario = monitoreo.simular_operacion("2012-07-01", "2012-12-31", pred)
    eventos = monitoreo.alarmas(diario)
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

from config.config import CONFIG
from src import servicio
from src.evaluate import ajustar, predecir_bicis, rmsle

EPSILON = 1e-4          # proporción mínima de un bin (evita log(0) en el PSI)
UMBRAL_SUBESTIMACION = 0.8   # una hora está subestimada si pred < 0.8 * real (error de más de 20 %)
UMBRAL_PSI = 0.25
DIAS_PSI = 7
UMBRAL_RMSLE = 0.475    # P90 del RMSLE diario del backtest de la Parte I (ficha 23)
DIAS_RMSLE = 3
TIPOS_PSI = ("psi_demanda", "psi_lag_24", "psi_demanda_mensual")


def cortes_referencia(serie_train, n_bins: int = 10) -> np.ndarray:
    """Cortes interiores (deciles por defecto) de la serie de referencia, sin NaN y sin repetidos.

    Con 10 bins devuelve 9 cortes (percentiles 10 a 90). Se calculan **solo con train**.
    """
    x = pd.Series(serie_train).dropna().to_numpy(float)
    if len(x) == 0:
        raise ValueError("la serie de referencia está vacía")
    return np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))


def _proporciones(x, cortes) -> np.ndarray:
    """Proporción de ``x`` en cada bin definido por ``cortes`` (el primero incluye todo lo que queda a la izquierda)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.full(len(cortes) + 1, np.nan)
    cuentas = np.bincount(np.searchsorted(cortes, x, side="right"), minlength=len(cortes) + 1)
    return cuentas / len(x)


def psi(referencia, actual, cortes) -> float:
    """Population Stability Index entre ``referencia`` y ``actual`` con los bins definidos por ``cortes``.

    ``PSI = sum((a_i - r_i) * ln(a_i / r_i))``. Los bins vacíos se reemplazan por ``EPSILON`` (1e-4).
    Regla práctica: < 0.1 estable, 0.1-0.25 cambio moderado, > 0.25 cambio importante.
    Devuelve NaN si ``actual`` (o ``referencia``) no tiene valores.
    """
    r, a = _proporciones(referencia, cortes), _proporciones(actual, cortes)
    if np.isnan(r).any() or np.isnan(a).any():
        return float("nan")
    r, a = np.clip(r, EPSILON, None), np.clip(a, EPSILON, None)
    return float(np.sum((a - r) * np.log(a / r)))


def metricas_dia(pred_df: pd.DataFrame, real) -> dict:
    """Métricas de un día: ``pred_df`` (salida de ``predecir_dia``: ``prediccion`` y ``lags_faltantes``) frente a ``real``.

    ``real`` tiene la misma longitud que ``pred_df`` (NaN en las horas sin registro). Devuelve:
    ``rmsle`` (solo horas con registro; NaN si no hay), ``pct_subestimacion`` (% de horas con registro y
    ``pred < 0.8 * real``), ``total_pred`` (24 h), ``total_real`` (horas con registro), ``horas_registro`` y
    ``lags_faltantes`` (suma sobre las horas del día).
    """
    pred = np.clip(pred_df["prediccion"].to_numpy(float), 0, None)
    real = np.asarray(real, float)
    if len(real) != len(pred):
        raise ValueError(f"pred_df tiene {len(pred)} filas y real {len(real)}")
    ok = ~np.isnan(real)
    n = int(ok.sum())
    return {
        "rmsle": rmsle(real, pred) if n else float("nan"),
        "pct_subestimacion": float(np.mean(pred[ok] < UMBRAL_SUBESTIMACION * real[ok]) * 100) if n else float("nan"),
        "total_pred": float(pred.sum()),
        "total_real": float(real[ok].sum()),
        "horas_registro": n,
        "lags_faltantes": int(pred_df["lags_faltantes"].sum()),
    }


def simular_operacion(desde, hasta, predictor, ventana_psi: int = 14) -> pd.DataFrame:
    """Replay diario de ``desde`` a ``hasta`` con ``src.servicio``: una fila por día.

    Cada día se predice como en operación: el historial es el real **anterior** al día. Columnas: las de
    ``metricas_dia`` más ``psi_demanda`` (demanda observada de los ``ventana_psi`` días hasta el día anterior frente a
    train) y ``psi_lag_24`` (los ``lag_24`` que recibió el modelo en esos mismos días; son la demanda desplazada un
    día, por lo que ambos PSI casi coinciden). Los cortes son los deciles de train. ``psi_demanda_mensual`` mide lo mismo
    frente a **todo el historial anterior al día 1 del mes** (lo que vería el modelo de la política mensual; en julio es train).
    """
    desde, hasta = pd.Timestamp(desde).normalize(), pd.Timestamp(hasta).normalize()
    if hasta < desde:
        raise ValueError("hasta es anterior a desde")
    ultima_train = pd.Timestamp(CONFIG["ultima_hora_train"])
    hist0 = servicio.datos_dia(pd.Timestamp(CONFIG["primera_hora_test"]).normalize())["historial"]
    train = hist0.loc[:ultima_train]
    cortes_dem = cortes_referencia(train)
    cortes_lag = cortes_referencia(train.shift(24))
    train_lag = train.shift(24).dropna()
    filas, ref_mes = [], {}
    for dia in pd.date_range(desde, hasta, freq="D"):
        d = servicio.datos_dia(dia)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = predictor.predecir_dia(dia, d["pronostico"], d["historial"], d["feriado"])
        m = metricas_dia(out, d["real"].to_numpy())
        h = d["historial"]
        ini = dia - pd.Timedelta(days=ventana_psi)
        ventana = h.loc[ini: dia - pd.Timedelta(hours=1)]
        # lag_24 que recibió el modelo en los días [dia - ventana, dia - 1]: cnt de 24 h antes (incluye el día previo a la ventana)
        lag24 = h.shift(24).loc[ini: dia - pd.Timedelta(hours=1)]
        inicio_mes = dia.replace(day=1)
        if inicio_mes not in ref_mes:  # referencia de la política mensual: historial anterior al día 1 del mes (train en julio)
            r = h.loc[: inicio_mes - pd.Timedelta(hours=1)].dropna()
            ref_mes[inicio_mes] = (r, cortes_referencia(r))
        filas.append({"fecha": dia, **m,
                      "psi_demanda": psi(train, ventana, cortes_dem),
                      "psi_lag_24": psi(train_lag, lag24, cortes_lag),
                      "psi_demanda_mensual": psi(ref_mes[inicio_mes][0], ventana, ref_mes[inicio_mes][1])})
    return pd.DataFrame(filas)


def alarmas(diario: pd.DataFrame, umbral_psi: float = UMBRAL_PSI, dias_psi: int = DIAS_PSI,
            umbral_rmsle: float = UMBRAL_RMSLE, dias_rmsle: int = DIAS_RMSLE) -> pd.DataFrame:
    """Eventos de alarma sobre la tabla diaria de ``simular_operacion``.

    - ``psi_demanda``, ``psi_lag_24`` y ``psi_demanda_mensual`` (las que existan en ``diario``): PSI > ``umbral_psi`` durante ``dias_psi`` días seguidos.
    - ``error_rmsle``: RMSLE diario > ``umbral_rmsle`` durante ``dias_rmsle`` días seguidos.

    Un día sin dato (NaN) no excede el umbral y corta la racha. Devuelve una fila por racha:
    ``tipo``, ``inicio`` (primer día de la racha), ``fin`` (último), ``dias``, ``dia_alarma`` (día en que se
    habría disparado: el de la racha número ``dias_*``) y ``valor_max``.
    """
    d = diario.sort_values("fecha").reset_index(drop=True)
    fechas = pd.to_datetime(d["fecha"]).to_numpy()
    reglas = [(c, c, umbral_psi, dias_psi) for c in TIPOS_PSI if c in d.columns]
    reglas.append(("error_rmsle", "rmsle", umbral_rmsle, dias_rmsle))
    filas = []
    for tipo, col, umbral, minimo in reglas:
        v = d[col].to_numpy(float)
        excede = np.nan_to_num(v, nan=-np.inf) > umbral
        # una racha continua requiere días consecutivos del calendario
        consecutivo = np.r_[True, np.diff(fechas) == np.timedelta64(1, "D")]
        for i, j in _rachas_calendario(excede, consecutivo, minimo):
            filas.append({"tipo": tipo, "inicio": pd.Timestamp(fechas[i]), "fin": pd.Timestamp(fechas[j]), "dias": j - i + 1,
                          "dia_alarma": pd.Timestamp(fechas[i + minimo - 1]), "valor_max": float(np.nanmax(v[i:j + 1]))})
    cols = ["tipo", "inicio", "fin", "dias", "dia_alarma", "valor_max"]
    return pd.DataFrame(filas, columns=cols).sort_values(["inicio", "tipo"]).reset_index(drop=True)


def _rachas_calendario(excede: np.ndarray, consecutivo: np.ndarray, minimo: int):
    """Como ``_rachas`` pero una racha se corta si el día no es consecutivo del anterior (``consecutivo[i]`` False)."""
    res, i, n = [], 0, len(excede)
    while i < n:
        if excede[i]:
            j = i
            while j + 1 < n and excede[j + 1] and consecutivo[j + 1]:
                j += 1
            if j - i + 1 >= minimo:
                res.append((i, j))
            i = j + 1
        else:
            i += 1
    return res


def dias_con_alarma(diario: pd.DataFrame, eventos: pd.DataFrame) -> pd.DataFrame:
    """Marca en ``diario`` los días cubiertos por algún evento: una columna booleana ``alarma_<tipo>`` por tipo."""
    out = diario.copy()
    fecha = pd.to_datetime(out["fecha"])
    for tipo in (*TIPOS_PSI, "error_rmsle"):
        marca = np.zeros(len(out), bool)
        for _, e in eventos[eventos["tipo"] == tipo].iterrows():
            marca |= ((fecha >= e["inicio"]) & (fecha <= e["fin"])).to_numpy()
        out[f"alarma_{tipo}"] = marca
    return out


def simular_reentrenamiento_mensual(pipe, X, y, modelo_base, meses=(8, 9, 10, 11, 12), anio: int = 2012,
                                    log_target: bool = True) -> pd.DataFrame:
    """Política mensual: el día 1 de cada mes de ``meses`` se reentrena con todo lo anterior y se predice ese mes.

    ``pipe`` (sin ajustar), ``X`` e ``y`` salen de ``scripts/registrar_referencia_parte1.preparar_referencia(solo_train=False)``
    (misma configuración que el modelo final; las filas con target de todo el dataset y los lags calculados con el real,
    igual que en operación). ``modelo_base`` es el pipeline ya ajustado con train (sin reentrenar). Cada reentrenamiento usa
    solo las filas **anteriores** al día 1 del mes. Devuelve por mes ``rmsle_sin`` y ``rmsle_con`` (más ``filas``,
    ``filas_train``) y una fila final ``mes = 'global'`` que une julio (sin reentrenar en ambas políticas) con los meses simulados.
    """
    y = pd.Series(np.asarray(y, float), index=X.index)
    filas, reales, p_sin, p_con = [], [], [], []
    for mes in (7, *meses):  # julio: el modelo de evaluación aún no tiene nada que reentrenar
        ini = pd.Timestamp(year=anio, month=mes, day=1)
        fin = ini + pd.offsets.MonthBegin(1)
        en_mes = (X.index >= ini) & (X.index < fin)
        Xm, ym = X.loc[en_mes], y.loc[en_mes]
        sin = predecir_bicis(modelo_base, Xm, log_target)
        if mes == 7:
            con, n_tr = sin, int((X.index < ini).sum())
        else:
            antes = X.index < ini
            nuevo = ajustar(clone(pipe), X.loc[antes], y.loc[antes].to_numpy(), log_target)
            con, n_tr = predecir_bicis(nuevo, Xm, log_target), int(antes.sum())
        filas.append({"mes": f"{anio}-{mes:02d}", "filas": len(Xm), "filas_train": n_tr,
                      "rmsle_sin": rmsle(ym, sin), "rmsle_con": rmsle(ym, con)})
        reales.append(ym.to_numpy()); p_sin.append(sin); p_con.append(con)
    ys, ps, pc = np.concatenate(reales), np.concatenate(p_sin), np.concatenate(p_con)
    filas.append({"mes": "global", "filas": len(ys), "filas_train": np.nan, "rmsle_sin": rmsle(ys, ps), "rmsle_con": rmsle(ys, pc)})
    out = pd.DataFrame(filas)
    out["mejora_pct"] = (out["rmsle_sin"] - out["rmsle_con"]) / out["rmsle_sin"] * 100
    return out
