"""Clima y calendario para el simulador «después del dataset» (S7-T4).

Convierte un ingreso simple por día (condición, temperatura mínima y máxima, humedad media y viento medio) en las
24 horas que espera el modelo, y arma el calendario de una fecha futura (feriados de EE. UU. incluidos).

Escalas del dataset UCI (las mismas de ``src/predict.py``; el modelo recibe los valores normalizados)::

    temp      = temp_c / 41        atemp = atemp_c / 50
    hum       = hum_pct / 100      windspeed = viento_kmh / 67

Método de la curva diurna (forma media por hora y estación, calculada con 2011-2012 completos):

* **Temperatura.** Por cada día con al menos 20 horas válidas se normaliza ``(T - Tmin_dia) / (Tmax_dia - Tmin_dia)`` y se
  promedia por (estación, hora). La forma media se reescala para que valga exactamente 0 en su mínimo y 1 en su máximo, y
  la temperatura horaria es ``Tmin + forma * (Tmax - Tmin)``: respeta el mínimo y el máximo ingresados.
* **Humedad.** El ingreso es la humedad media del día. La desviación media por (estación, hora) respecto de la media diaria
  (centrada en cero sobre las 24 h) se suma a la media ingresada y se recorta a [0, 100].
* **Viento.** El ingreso es el viento medio del día. El factor medio por (estación, hora) ``viento_hora / media_diaria``
  (normalizado a media 1) multiplica la media ingresada.
* **Sensación térmica** (``atemp``): regresión lineal por mínimos cuadrados ``atemp_c ~ temp_c + hum_pct + viento_kmh`` sobre
  todo el dataset (se excluyen las 2 horas con ``atemp = 0`` que son un error de registro conocido).

Decisión: la curva usa **todo 2011-2012** porque el simulador usa el modelo de producción (entrenado con todo el dataset);
``curvas_diurnas(hasta=...)`` permite restringirla (por ejemplo, a 2012-06-30) si se quisiera el modelo de evaluación.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from src import predict
from src.data_loader import load_data

NOMBRES_DIA = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
NOMBRES_ESTACION = {1: "invierno", 2: "primavera", 3: "verano", 4: "otoño"}
NOMBRES_CLIMA = {1: "Despejado o pocas nubes", 2: "Nublado o con niebla", 3: "Lluvia o nieve ligera", 4: "Lluvia fuerte o tormenta"}
MIN_HORAS_DIA = 20  # horas válidas mínimas de un día para entrar en la curva diurna

# Rango observado en el dataset (temp_c, hum_pct, viento_kmh); fuera de él el modelo extrapola (los árboles repiten el borde)
RANGO_ENTRENAMIENTO = {"temp_c": (0.8, 41.0), "hum_pct": (0.0, 100.0), "windspeed_kmh": (0.0, 57.0)}

# Plantillas de clima por día: condición weathersit, temperatura mínima y máxima (°C), humedad media (%), viento medio (km/h)
PLANTILLAS = {
    "Día soleado de invierno": {"weathersit": 1, "tmin": 1.0, "tmax": 9.0, "hum": 50.0, "viento": 12.0},
    "Día templado": {"weathersit": 1, "tmin": 8.0, "tmax": 18.0, "hum": 60.0, "viento": 10.0},
    "Día lluvioso": {"weathersit": 3, "tmin": 6.0, "tmax": 11.0, "hum": 88.0, "viento": 15.0},
    # El dataset solo tiene 3 horas de weathersit 4: la nevada ligera se modela con 3 (lluvia o nieve ligera)
    "Nevada": {"weathersit": 3, "tmin": -3.0, "tmax": 1.0, "hum": 80.0, "viento": 14.0},
}
PLANTILLA_DEFECTO = "Día soleado de invierno"


# --------------------------------------------------------------------------------------------------------------------
# Calendario
# --------------------------------------------------------------------------------------------------------------------
def _enesimo_dia(anio: int, mes: int, dia_semana: int, n: int) -> pd.Timestamp:
    """El ``n``-ésimo ``dia_semana`` (0 = lunes) del mes; ``n = -1`` es el último."""
    dias = pd.date_range(f"{anio}-{mes:02d}-01", periods=pd.Period(f"{anio}-{mes:02d}").days_in_month, freq="D")
    c = [d for d in dias if d.dayofweek == dia_semana]
    return c[n - 1] if n > 0 else c[-1]


def _observado(f: pd.Timestamp) -> pd.Timestamp:
    """Regla federal: si cae sábado se observa el viernes; si cae domingo, el lunes."""
    if f.dayofweek == 5:
        return f - pd.Timedelta(days=1)
    if f.dayofweek == 6:
        return f + pd.Timedelta(days=1)
    return f


def feriados_eeuu(anio: int) -> dict:
    """Feriados observados de Washington D. C. en ``anio``: ``{Timestamp: nombre}``.

    Los 10 federales (con la regla de observancia) y el Día de la Emancipación de D. C. (16 de abril), que el dataset
    de 2011 y 2012 también marca como feriado. Se verificó que coincide con la columna ``holiday`` de ``hour.csv``.
    """
    fijos = {(1, 1): "Año Nuevo", (7, 4): "Día de la Independencia", (11, 11): "Día de los Veteranos", (12, 25): "Navidad",
             (4, 16): "Día de la Emancipación (D. C.)"}
    out = {_observado(pd.Timestamp(anio, m, d)): n for (m, d), n in fijos.items()}
    out.update({_enesimo_dia(anio, 1, 0, 3): "Día de Martin Luther King Jr.", _enesimo_dia(anio, 2, 0, 3): "Día de los Presidentes",
                _enesimo_dia(anio, 5, 0, -1): "Día de los Caídos (Memorial Day)", _enesimo_dia(anio, 9, 0, 1): "Día del Trabajo (Labor Day)",
                _enesimo_dia(anio, 10, 0, 2): "Día de la Raza (Columbus Day)", _enesimo_dia(anio, 11, 3, 4): "Día de Acción de Gracias"})
    return dict(sorted(out.items()))


def calendario(fecha, feriado=None) -> dict:
    """Calendario automático de ``fecha``: año, mes, estación, día de la semana, feriado y día laborable.

    ``feriado``: ``None`` usa los feriados de EE. UU.; ``True``/``False`` fuerza el valor (opción de marcar o desmarcar).
    ``workingday`` sigue la regla del dataset: lunes a viernes que no son feriado. ``weekday_uci`` usa 0 = domingo.
    """
    f = pd.Timestamp(fecha).normalize()
    oficial = feriados_eeuu(f.year).get(f)
    es_feriado = bool(oficial) if feriado is None else bool(feriado)
    nombre = oficial if oficial else ("Feriado marcado por el usuario" if es_feriado else "")
    est = predict.estacion(f)
    return {"fecha": f, "anio": f.year, "mes": f.month, "estacion": est, "estacion_nombre": NOMBRES_ESTACION[est],
            "dia_semana": int(f.dayofweek), "dia_nombre": NOMBRES_DIA[f.dayofweek], "weekday_uci": int((f.dayofweek + 1) % 7),
            "feriado": es_feriado, "nombre_feriado": nombre, "workingday": bool(f.dayofweek < 5 and not es_feriado)}


# --------------------------------------------------------------------------------------------------------------------
# Curva diurna y sensación térmica (aprendidas del dataset)
# --------------------------------------------------------------------------------------------------------------------
def _datos_validos(hasta=None) -> pd.DataFrame:
    """Horas con clima registrado, en unidades físicas (°C, %, km/h)."""
    df = load_data().dropna(subset=["temp"])
    if hasta is not None:
        df = df.loc[: pd.Timestamp(hasta) + pd.Timedelta(hours=23)]
    e = predict.ESCALAS
    return pd.DataFrame({"dia": df.index.normalize(), "hr": df["hr"].to_numpy(), "season": df["season"].to_numpy(),
                         "temp_c": df["temp"].to_numpy() * e["temp"], "atemp_c": df["atemp"].to_numpy() * e["atemp"],
                         "hum_pct": df["hum"].to_numpy() * e["hum"], "windspeed_kmh": df["windspeed"].to_numpy() * e["windspeed"]})


@lru_cache(maxsize=4)
def curvas_diurnas(hasta=None) -> dict:
    """Formas medias por hora y estación: ``forma_temp`` (0 a 1), ``dev_hum`` (puntos de %) y ``factor_viento`` (media 1).

    Cada valor es un DataFrame ``estación (1..4) x hora (0..23)``. ``hasta``: último día que entra al cálculo (``None`` = todo).
    """
    d = _datos_validos(hasta)
    g = d.groupby("dia")
    d = d[g["hr"].transform("size") >= MIN_HORAS_DIA].copy()
    g = d.groupby("dia")
    rango = (g["temp_c"].transform("max") - g["temp_c"].transform("min")).replace(0, np.nan)
    d["forma"] = (d["temp_c"] - g["temp_c"].transform("min")) / rango
    d["dev_hum"] = d["hum_pct"] - g["hum_pct"].transform("mean")
    media_v = g["windspeed_kmh"].transform("mean").replace(0, np.nan)
    d["factor_v"] = d["windspeed_kmh"] / media_v
    por = d.groupby(["season", "hr"])
    forma = por["forma"].mean().unstack()
    forma = forma.sub(forma.min(axis=1), axis=0).div(forma.max(axis=1) - forma.min(axis=1), axis=0)  # min 0 y max 1 exactos
    dev = por["dev_hum"].mean().unstack()
    dev = dev.sub(dev.mean(axis=1), axis=0)
    fv = por["factor_v"].mean().unstack()
    fv = fv.div(fv.mean(axis=1), axis=0)
    return {"forma_temp": forma, "dev_hum": dev, "factor_viento": fv}


@lru_cache(maxsize=1)
def modelo_atemp() -> dict:
    """Regresión ``atemp_c = b0 + b1 temp_c + b2 hum_pct + b3 viento_kmh`` (mínimos cuadrados). Devuelve coeficientes y R²."""
    d = _datos_validos()
    d = d[d["atemp_c"] > 0]  # 2 horas con atemp = 0: error de registro
    A = np.column_stack([np.ones(len(d)), d["temp_c"], d["hum_pct"], d["windspeed_kmh"]])
    coef, *_ = np.linalg.lstsq(A, d["atemp_c"].to_numpy(), rcond=None)
    res = d["atemp_c"].to_numpy() - A @ coef
    r2 = 1 - float(res.var() / d["atemp_c"].var())
    return {"coef": coef, "r2": r2, "rmse": float(np.sqrt(np.mean(res ** 2)))}


def estimar_atemp(temp_c, hum_pct, viento_kmh) -> np.ndarray:
    """Sensación térmica (°C) estimada con ``modelo_atemp``."""
    b = modelo_atemp()["coef"]
    return b[0] + b[1] * np.asarray(temp_c, float) + b[2] * np.asarray(hum_pct, float) + b[3] * np.asarray(viento_kmh, float)


# --------------------------------------------------------------------------------------------------------------------
# Ingreso simple -> 24 horas
# --------------------------------------------------------------------------------------------------------------------
def validar_ingreso(weathersit, tmin, tmax, hum, viento) -> None:
    """``ValueError`` con un mensaje claro si el ingreso simple no es coherente."""
    if int(weathersit) != weathersit or int(weathersit) not in NOMBRES_CLIMA:
        raise ValueError(f"La condición del clima debe ser 1, 2, 3 o 4; llegó {weathersit!r}.")
    for nombre, v in (("temperatura mínima", tmin), ("temperatura máxima", tmax), ("humedad", hum), ("viento", viento)):
        if v is None or pd.isna(v):
            raise ValueError(f"Falta la {nombre}.")
    if tmin > tmax:
        raise ValueError(f"La temperatura mínima ({tmin:g} °C) no puede ser mayor que la máxima ({tmax:g} °C).")
    lo, hi = predict.RANGOS["temp_c"]
    if not (lo <= tmin and tmax <= hi):
        raise ValueError(f"La temperatura debe estar entre {lo:g} y {hi:g} °C.")
    if not 0 <= hum <= 100:
        raise ValueError(f"La humedad debe estar entre 0 y 100 %; llegó {hum:g}.")
    if not 0 <= viento <= predict.RANGOS["windspeed_kmh"][1]:
        raise ValueError(f"El viento debe estar entre 0 y {predict.RANGOS['windspeed_kmh'][1]:g} km/h; llegó {viento:g}.")


def avisos_extrapolacion(tmin, tmax, hum, viento) -> list:
    """Avisos cuando el ingreso sale del rango visto en el entrenamiento (el modelo extrapola)."""
    av = []
    lo, hi = RANGO_ENTRENAMIENTO["temp_c"]
    if tmin < lo or tmax > hi:
        av.append(f"temperatura fuera del rango del entrenamiento ({lo:g} a {hi:g} °C)")
    if viento > RANGO_ENTRENAMIENTO["windspeed_kmh"][1]:
        av.append(f"viento sobre el máximo del entrenamiento ({RANGO_ENTRENAMIENTO['windspeed_kmh'][1]:g} km/h)")
    return av


def dia_a_horas(fecha, weathersit, tmin, tmax, hum, viento, hasta=None) -> pd.DataFrame:
    """24 filas para el modelo a partir del ingreso simple de un día.

    Columnas: ``hr``, ``weathersit``, ``temp_c``, ``atemp_c``, ``hum_pct``, ``windspeed_kmh`` (esquema de ``predict.py``) y las
    normalizadas del dataset UCI ``temp``, ``atemp``, ``hum``, ``windspeed``. La temperatura horaria llega exactamente a ``tmin``
    y ``tmax``; ``hum`` y ``viento`` son las medias del día. ``hasta``: ver ``curvas_diurnas``.
    """
    validar_ingreso(weathersit, tmin, tmax, hum, viento)
    est = predict.estacion(pd.Timestamp(fecha))
    c = curvas_diurnas(hasta)
    hr = np.arange(24)
    temp = tmin + c["forma_temp"].loc[est].to_numpy() * (tmax - tmin)
    h = np.clip(hum + c["dev_hum"].loc[est].to_numpy(), 0, 100)
    v = np.clip(viento * c["factor_viento"].loc[est].to_numpy(), 0, predict.RANGOS["windspeed_kmh"][1])
    at = np.clip(estimar_atemp(temp, h, v), *predict.RANGOS["atemp_c"])
    e = predict.ESCALAS
    return pd.DataFrame({"hr": hr, "weathersit": int(weathersit), "temp_c": temp, "atemp_c": at, "hum_pct": h, "windspeed_kmh": v,
                         "temp": temp / e["temp"], "atemp": at / e["atemp"], "hum": h / e["hum"], "windspeed": v / e["windspeed"]})


def resumen_clima(weathersit, tmin, tmax, hum, viento) -> str:
    """Texto corto del clima de un día para la tabla de resultados."""
    return f"{NOMBRES_CLIMA[int(weathersit)]}, {tmin:g} a {tmax:g} °C, humedad {hum:g} %, viento {viento:g} km/h"
