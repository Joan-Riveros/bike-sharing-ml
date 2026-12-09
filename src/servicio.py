"""Fachada de inferencia (plan de la Parte II, §3.2): el único punto de entrada para predecir.

La app y las pruebas importan **solo** este módulo; no cargan joblibs ni arman features por su cuenta.
Reutiliza ``src/predict.py`` (validación de entrada, construcción de features y advertencias).

    from src.servicio import cargar_predictor, datos_dia
    pred = cargar_predictor("lgbm", "evaluacion")
    d = datos_dia("2012-09-12")
    out = pred.predecir_dia("2012-09-12", d["pronostico"], d["historial"], d["feriado"])

Salida de ``predecir_dia``: DataFrame indexado por ``fecha_hora`` con ``hr``, ``prediccion`` (bicicletas, >= 0),
``lags_faltantes`` y ``respaldo`` (bool; por ahora siempre ``False``, lo usará el respaldo de días análogos).
"""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from config.config import CONFIG
from src import predict
from src.data_loader import load_data

USOS = ("evaluacion", "produccion")
RUTAS_MODELO = {"evaluacion": CONFIG["modelo_final"]["ruta"],
                "produccion": CONFIG["dir_models"] / "prod" / "lgbm.joblib"}
_AYUDA_MODELO = {"evaluacion": "Se genera ejecutando notebooks/07_evaluacion_final_test.ipynb.",
                 "produccion": "Se genera con: python scripts/entrenar_produccion.py"}
_PREDICTORES = {}  # caché: una carga por (nombre, uso) por proceso


class Predictor:
    """Interfaz común de todo predictor de la Parte II (lgbm, ensamble, redes, análogos...)."""
    nombre: str = ""
    uso: str = ""

    def predecir_dia(self, fecha, pronostico: pd.DataFrame, historial_cnt: pd.Series, feriado: bool) -> pd.DataFrame:
        """Predice las 24 horas de ``fecha``. Devuelve ``hr``, ``prediccion``, ``lags_faltantes`` y ``respaldo``."""
        raise NotImplementedError


class PredictorLGBM(Predictor):
    """LightGBM con lags 24/168/336: envuelve el paquete joblib y delega en ``src/predict.py``."""
    nombre = "lgbm"

    def __init__(self, paquete: dict, uso: str):
        self.paquete, self.uso = paquete, uso

    def predecir_dia(self, fecha, pronostico, historial_cnt, feriado: bool = False) -> pd.DataFrame:
        out = predict.predecir_dia(fecha, pronostico, historial_cnt, feriado, modelo=self.paquete)
        out.insert(0, "hr", out.index.hour)
        out["respaldo"] = False
        return out


_CLASES = {"lgbm": PredictorLGBM}
_FABRICAS = {}  # punto de extensión: nombre -> función ``fabrica(uso) -> Predictor`` (ensamble, redes, análogos...)


def registrar_predictor(nombre: str, fabrica) -> None:
    """Registra un predictor nuevo por nombre. ``fabrica(uso)`` recibe «evaluacion» o «produccion» y devuelve un ``Predictor``.

    Con eso ``cargar_predictor(nombre, uso)`` lo entrega (con caché) y las pestañas de la app que listan
    ``predictores_disponibles()`` lo ofrecen sin más cambios. No puede pisar a ``lgbm``.
    """
    if nombre in _CLASES or nombre in _FABRICAS:
        raise ValueError(f"Ya existe un predictor llamado {nombre!r}")
    _FABRICAS[nombre] = fabrica


def predictores_disponibles() -> list:
    """Nombres de los predictores que ``cargar_predictor`` sabe construir (el LightGBM más los registrados)."""
    return sorted(set(_CLASES) | set(_FABRICAS))


def cargar_predictor(nombre: str = "lgbm", uso: str = "evaluacion") -> Predictor:
    """Devuelve el predictor ``nombre`` para el ``uso`` («evaluacion» o «produccion»); se cachea en memoria.

    ``ValueError`` si el nombre o el uso no existen; ``FileNotFoundError`` (con instrucciones) si falta el modelo.
    """
    if nombre not in _CLASES and nombre not in _FABRICAS:
        raise ValueError(f"Predictor desconocido: {nombre!r}. Opciones: {predictores_disponibles()}")
    if uso not in USOS:
        raise ValueError(f"Uso desconocido: {uso!r}. Opciones: {USOS}")
    if nombre in _FABRICAS:
        if (nombre, uso) not in _PREDICTORES:
            _PREDICTORES[(nombre, uso)] = _FABRICAS[nombre](uso)
        return _PREDICTORES[(nombre, uso)]
    if (nombre, uso) not in _PREDICTORES:
        ruta = RUTAS_MODELO[uso]
        if not ruta.exists():
            raise FileNotFoundError(f"No existe {ruta}. {_AYUDA_MODELO[uso]}")
        paquete = joblib.load(ruta)
        assert {"pipeline", "log_target", "lags"} <= set(paquete), f"{ruta} no es un paquete del modelo final"
        _PREDICTORES[(nombre, uso)] = _CLASES[nombre](paquete, uso)
    return _PREDICTORES[(nombre, uso)]


def pronosticar_semana(predictor, fecha_inicio, pronosticos: list, historial_cnt: pd.Series, feriados: list) -> pd.DataFrame:
    """Encadena de 1 a 7 días desde ``fecha_inicio``: el día k usa como historial el real más las predicciones previas.

    ``pronosticos`` y ``feriados`` tienen un elemento por día. Devuelve las filas de todos los días con la
    columna extra ``dia_horizonte`` (1..n). Los lags que caen en días ya pronosticados salen de la predicción, no del real.
    """
    n = len(pronosticos)
    if not 1 <= n <= 7:
        raise ValueError(f"se pueden encadenar de 1 a 7 días; llegaron {n}")
    if len(feriados) != n:
        raise ValueError(f"se esperaban {n} valores de feriado y llegaron {len(feriados)}")
    inicio = pd.Timestamp(fecha_inicio).normalize()
    historial = historial_cnt
    partes = []
    for k in range(n):
        dia = inicio + pd.Timedelta(days=k)
        out = predictor.predecir_dia(dia, pronosticos[k], historial, bool(feriados[k]))
        partes.append(out.assign(dia_horizonte=k + 1))
        historial = pd.concat([historial, out["prediccion"].rename(historial.name)])
    return pd.concat(partes)


@lru_cache(maxsize=1)
def _datos() -> pd.DataFrame:
    """Dataset completo (una carga por proceso) con el clima de las horas ausentes imputado en el tiempo."""
    df = load_data()
    df["clima_imputado"] = df["temp"].isna()
    cols = ["temp", "atemp", "hum", "windspeed"]
    df[cols] = df[cols].interpolate(method="time", limit_direction="both")
    df["weathersit"] = df["weathersit"].interpolate(method="time", limit_direction="both").round().clip(1, 4)
    return df


def datos_dia(fecha) -> dict:
    """Entradas de ``predecir_dia`` para un día del dataset (2011-01-01 a 2012-12-31), con el clima real como «pronóstico».

    Devuelve ``pronostico`` (24 filas con el esquema de ``predict.py`` y la columna ``clima_imputado``),
    ``historial`` (cnt estrictamente anterior al día), ``feriado`` (bool) y ``real`` (cnt de las 24 horas; NaN si falta).
    Las horas sin registro no tienen clima: se interpolan en el tiempo (valor más cercano en los bordes) y se marcan.
    """
    fecha = pd.Timestamp(fecha).normalize()
    if not pd.Timestamp(CONFIG["fecha_inicio"]).normalize() <= fecha <= pd.Timestamp(CONFIG["fecha_fin"]).normalize():
        raise ValueError(f"{fecha.date()} está fuera del dataset (2011-01-01 a 2012-12-31)")
    df = _datos()
    d = df.loc[fecha: fecha + pd.Timedelta(hours=23)]
    e = predict.ESCALAS
    pron = pd.DataFrame({"hr": d["hr"].to_numpy(), "weathersit": d["weathersit"].astype(int).to_numpy(),
                         "temp_c": d["temp"].to_numpy() * e["temp"], "atemp_c": d["atemp"].to_numpy() * e["atemp"],
                         "hum_pct": d["hum"].to_numpy() * e["hum"], "windspeed_kmh": d["windspeed"].to_numpy() * e["windspeed"],
                         "clima_imputado": d["clima_imputado"].to_numpy()})
    return {"pronostico": pron, "historial": df.loc[: fecha - pd.Timedelta(hours=1), "cnt"].copy(),
            "feriado": bool(d["holiday"].iloc[0]), "real": d["cnt"].copy()}


def ultimo_historial(dias: int = 14) -> pd.Series:
    """Los últimos ``dias`` días reales del dataset (hasta 2012-12-31 23:00), para el simulador «después del dataset»."""
    if dias < 1:
        raise ValueError("dias debe ser >= 1")
    return _datos()["cnt"].iloc[-24 * dias:].copy()
