"""Predictores de la Parte II registrados en ``src/servicio.py`` (S6-T7b): LightGBM de semillas y sin lags, GRU, TCN, Chronos-2 y ensamble.

Todos son de uso «evaluacion» (entrenados hasta 2012-06-30), salvo ``lgbm_sin_lags``, que también existe en «produccion»
(es el respaldo cuando faltan todos los lags). Los componentes de producción del ensamble se entrenan en S8.

Carga perezosa: este módulo no importa torch ni chronos. Cada predictor se construye (y entonces importa lo que necesita)
solo cuando alguien pide ``cargar_predictor(nombre)``; mientras tanto ``registrar_todos`` solo declara, por cada nombre, una
función barata que comprueba si están los pesos y las librerías (``importlib.util.find_spec``, existencia de archivos). Si
faltan, el predictor no aparece en ``predictores_disponibles`` y ``motivos_no_disponibles`` explica qué falta.

El ensamble es el candidato C de la ficha 30: ``lgbm_semillas + chronos2 + tcn`` con pesos iguales en escala log
(``src.ensamble.combinar_log``), la misma combinación de los OOF.
"""
import os
import time
from importlib.util import find_spec

import joblib
import numpy as np
import pandas as pd

from config.config import CONFIG
from src import ensamble, predict
from src.evaluate import predecir_bicis
from src.servicio import Predictor, PredictorConRespaldo, registrar_predictor

DIR = CONFIG["dir_models"]
RUTAS = {"lgbm_semillas": {"evaluacion": DIR / "lgbm_semillas.joblib"},
         "lgbm_sin_lags": {"evaluacion": DIR / "lgbm_sin_lags.joblib", "produccion": DIR / "prod" / "lgbm_sin_lags.joblib"},
         "gru": {"evaluacion": DIR / "dl" / "gru_embeddings.pt"},
         "tcn": {"evaluacion": DIR / "dl" / "tcn.pt"}}
COMPONENTES_ENSAMBLE = ("lgbm_semillas", "chronos2", "tcn")      # candidato C (ficha 30)
CHRONOS_ID = "amazon/chronos-2"
CHRONOS_CONTEXTO_H = 1008                                        # contexto de la variante elegida en S6-T4
COV_CLIMA = ["temp", "atemp", "hum", "windspeed", "weathersit"]
COV_CAL = ["hr", "weekday", "workingday", "holiday"]
COV = COV_CLIMA + COV_CAL
HILOS = min(8, os.cpu_count() or 1)


# ----------------------------------------------------------------------------------------------- disponibilidad (sin importar torch)
def _ruta_ok(nombre: str, uso: str) -> tuple:
    ruta = RUTAS[nombre].get(uso)
    if ruta is None:
        return False, "solo existe el modelo de evaluación; el de producción se entrena en S8"
    if not ruta.exists():
        return False, f"falta {ruta.relative_to(CONFIG['dir_models'].parent).as_posix()} (se genera con scripts/entrenar_componentes.py)"
    return True, ""


def _requiere(*librerias: str) -> tuple:
    faltan = [m for m in librerias if find_spec(m) is None]
    return (False, f"no está instalada la librería {', '.join(faltan)}") if faltan else (True, "")


def _con_torch(nombre: str):
    def f(uso: str) -> tuple:
        ok, motivo = _requiere("torch")
        return (ok, motivo) if not ok else _ruta_ok(nombre, uso)
    return f


def _chronos_cache() -> bool:
    """``True`` si los pesos de Chronos-2 están en la caché local de Hugging Face (o en ``BIKE_CHRONOS2_RUTA``)."""
    if os.environ.get("BIKE_CHRONOS2_RUTA"):
        return os.path.isdir(os.environ["BIKE_CHRONOS2_RUTA"])
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(CHRONOS_ID, "config.json"), str)
    except Exception:
        return False


def _disp_chronos(uso: str) -> tuple:
    if uso != "evaluacion":
        return False, "solo existe en evaluación (sin reentrenar); el componente de producción se define en S8"
    ok, motivo = _requiere("torch", "chronos")
    if not ok:
        return False, motivo
    if not _chronos_cache():
        return False, f"los pesos de {CHRONOS_ID} (unos 478 MB) no están en la caché de Hugging Face (descárguelos con Chronos2Pipeline.from_pretrained o defina BIKE_CHRONOS2_RUTA)"
    return True, ""


def _disp_ensamble(uso: str) -> tuple:
    if uso != "evaluacion":
        return False, "los componentes de producción del ensamble se entrenan en S8"
    comp = {"lgbm_semillas": _ruta_ok("lgbm_semillas", uso), "chronos2": _disp_chronos(uso), "tcn": _con_torch("tcn")(uso)}
    mal = [f"{n}: {m}" for n, (ok, m) in comp.items() if not ok]
    return (False, "faltan componentes (" + "; ".join(mal) + ")") if mal else (True, "")


# ----------------------------------------------------------------------------------------------- LightGBM
class PredictorLGBMSemillas(PredictorConRespaldo):
    """Promedio en escala log de 5 LightGBM con lags (semillas 1 a 5, ``subsample=0.8``): la «LightGBM v2» de la ficha 25."""
    nombre = "lgbm_semillas"

    def __init__(self, paquete: dict, uso: str):
        self.paquete, self.uso = paquete, uso

    def _base(self, fecha, pronostico, historial_cnt, feriado: bool = False) -> pd.DataFrame:
        X = predict.construir_entrada(fecha, pronostico, historial_cnt, feriado)
        logs = np.mean([np.log1p(predecir_bicis(p, X, self.paquete["log_target"])) for p in self.paquete["pipelines"]], axis=0)
        lags = list(self.paquete["lags"])
        return pd.DataFrame({"hr": X["hr"].to_numpy(), "prediccion": np.clip(np.expm1(logs), 0, None),
                             "lags_faltantes": X[lags].isna().sum(axis=1).to_numpy()}, index=X.index)


class PredictorLGBMSinLags(Predictor):
    """LightGBM de la Parte I sin lags (ficha 7): solo clima y calendario. Es el respaldo de los demás cuando no hay historial.

    No aplica respaldo a sí mismo: ``_base`` y ``predecir_dia`` devuelven lo mismo, con ``respaldo = False``.
    """
    nombre = "lgbm_sin_lags"

    def __init__(self, paquete: dict, uso: str):
        self.paquete, self.uso = paquete, uso

    def _base(self, fecha, pronostico, historial_cnt, feriado: bool = False) -> pd.DataFrame:
        from src import servicio
        X = predict.construir_entrada(fecha, pronostico, historial_cnt, feriado)   # incluye los lags, que este modelo ignora
        return pd.DataFrame({"hr": X["hr"].to_numpy(), "prediccion": predecir_bicis(self.paquete["pipeline"], X, self.paquete["log_target"]),
                             "lags_faltantes": servicio.lags_faltantes(fecha, historial_cnt)}, index=X.index)

    def predecir_dia(self, fecha, pronostico, historial_cnt, feriado: bool = False) -> pd.DataFrame:
        out = self._base(fecha, pronostico, historial_cnt, feriado)
        out["respaldo"] = False
        return out


# ----------------------------------------------------------------------------------------------- redes y Chronos-2
class PredictorRed(PredictorConRespaldo):
    """GRU o TCN entrenadas hasta 2012-06-30 (``src/dl/inferencia.py``). ``redes`` es un ``RedesDia`` (promedia las semillas en log)."""

    def __init__(self, nombre: str, redes, uso: str):
        self.nombre, self.redes, self.uso = nombre, redes, uso

    def _base(self, fecha, pronostico, historial_cnt, feriado: bool = False) -> pd.DataFrame:
        from src import servicio
        fecha = pd.Timestamp(fecha).normalize()
        log = self.redes.predecir_log(fecha, pronostico, historial_cnt, feriado)
        horas = fecha + pd.to_timedelta(np.arange(24), unit="h")
        return pd.DataFrame({"hr": np.arange(24), "prediccion": np.clip(np.expm1(log), 0, None),
                             "lags_faltantes": servicio.lags_faltantes(fecha, historial_cnt)}, index=pd.DatetimeIndex(horas, name="fecha_hora"))


class PredictorChronos2(PredictorConRespaldo):
    """Chronos-2 sin reentrenar (S6-T4): contexto de 1 008 h de demanda y covariables de clima y calendario, cuantil 0.5.

    El clima de las horas pasadas del contexto se lee del dataset (``servicio._datos``); el del día a pronosticar es el
    ``pronostico`` recibido. Por eso solo sirve para días cuyo contexto cae dentro del dataset (evaluación).
    """
    nombre = "chronos2"

    def __init__(self, uso: str):
        import torch
        from chronos import Chronos2Pipeline
        torch.set_num_threads(HILOS)
        self.uso = uso
        self.pipe = Chronos2Pipeline.from_pretrained(os.environ.get("BIKE_CHRONOS2_RUTA") or CHRONOS_ID, device_map="cpu")

    @staticmethod
    def _covariables_futuras(fecha: pd.Timestamp, p: pd.DataFrame, feriado: bool) -> pd.DataFrame:
        e = predict.ESCALAS
        weekday = (fecha.dayofweek + 1) % 7
        return pd.DataFrame({"temp": p["temp_c"].to_numpy() / e["temp"], "atemp": p["atemp_c"].to_numpy() / e["atemp"],
                             "hum": p["hum_pct"].to_numpy() / e["hum"], "windspeed": p["windspeed_kmh"].to_numpy() / e["windspeed"],
                             "weathersit": p["weathersit"].to_numpy(), "hr": p["hr"].to_numpy(), "weekday": weekday,
                             "workingday": int(weekday in range(1, 6) and not feriado), "holiday": int(bool(feriado))})

    def _base(self, fecha, pronostico, historial_cnt, feriado: bool = False) -> pd.DataFrame:
        from src import servicio
        fecha = pd.Timestamp(fecha).normalize()
        p = predict.validar_pronostico(pronostico)
        if not isinstance(historial_cnt.index, pd.DatetimeIndex):
            raise ValueError("el historial debe tener un DatetimeIndex horario")
        if len(historial_cnt) and historial_cnt.index.max() >= fecha:
            raise ValueError("el historial contiene horas del día a pronosticar o posteriores (no se permiten datos del futuro)")
        datos = servicio._datos()
        idx = pd.date_range(fecha - pd.Timedelta(hours=CHRONOS_CONTEXTO_H), periods=CHRONOS_CONTEXTO_H, freq="h")
        idx = idx[idx >= datos.index[0]]
        if len(idx) == 0:
            raise ValueError(f"{fecha.date()} no tiene historial en el dataset para el contexto de Chronos-2")
        h = historial_cnt[~historial_cnt.index.duplicated()]
        ctx = pd.DataFrame({"item_id": "dia", "timestamp": idx, "target": h.reindex(idx).to_numpy(dtype=float)})
        ctx[COV] = datos[COV].reindex(idx).ffill().bfill().to_numpy()
        horas = fecha + pd.to_timedelta(np.arange(24), unit="h")
        fut = pd.DataFrame({"item_id": "dia", "timestamp": horas})
        fut[COV] = self._covariables_futuras(fecha, p, feriado)[COV].to_numpy()
        out = self.pipe.predict_df(ctx, future_df=fut, prediction_length=24, quantile_levels=[0.5], target="target",
                                   batch_size=256, context_length=len(idx))
        pred = out.sort_values("timestamp")["0.5"].to_numpy(dtype=float)
        return pd.DataFrame({"hr": np.arange(24), "prediccion": np.clip(pred, 0, None),
                             "lags_faltantes": servicio.lags_faltantes(fecha, historial_cnt)}, index=pd.DatetimeIndex(horas, name="fecha_hora"))


class PredictorEnsamble(PredictorConRespaldo):
    """Candidato C de la ficha 30: ``lgbm_semillas + chronos2 + tcn`` con pesos iguales en escala log (``src.ensamble``)."""
    nombre = "ensamble"

    def __init__(self, componentes: dict, uso: str):
        self.componentes, self.uso = componentes, uso
        self.pesos = ensamble.pesos_iguales(len(componentes))

    def _base(self, fecha, pronostico, historial_cnt, feriado: bool = False) -> pd.DataFrame:
        outs = [c._base(fecha, pronostico, historial_cnt, feriado) for c in self.componentes.values()]
        logs = np.column_stack([np.log1p(np.clip(o["prediccion"].to_numpy(dtype=float), 0, None)) for o in outs])
        base = outs[0]
        return pd.DataFrame({"hr": base["hr"].to_numpy(), "prediccion": np.clip(ensamble.combinar_log(logs, self.pesos), 0, None),
                             "lags_faltantes": base["lags_faltantes"].to_numpy()}, index=base.index)


# ----------------------------------------------------------------------------------------------- fábricas y registro
def _joblib(nombre: str):
    def fabrica(uso: str):
        paquete = joblib.load(RUTAS[nombre][uso])
        clase = {"lgbm_semillas": PredictorLGBMSemillas, "lgbm_sin_lags": PredictorLGBMSinLags}[nombre]
        return clase(paquete, uso)
    return fabrica


def _fabrica_gru(uso: str) -> PredictorRed:
    from src.dl import inferencia
    return PredictorRed("gru", inferencia.cargar_gru_redes(RUTAS["gru"][uso]), uso)


def _fabrica_tcn(uso: str) -> PredictorRed:
    from src.dl import inferencia
    return PredictorRed("tcn", inferencia.cargar_tcn(RUTAS["tcn"][uso]), uso)


def _fabrica_ensamble(uso: str) -> PredictorEnsamble:
    from src import servicio
    return PredictorEnsamble({n: servicio.cargar_predictor(n, uso) for n in COMPONENTES_ENSAMBLE}, uso)


def registrar_todos() -> None:
    """Declara en ``servicio`` los predictores de este módulo; se ejecuta al importar el módulo (``servicio`` lo importa al final)."""
    registrar_predictor("lgbm_semillas", _joblib("lgbm_semillas"), lambda uso: _ruta_ok("lgbm_semillas", uso))
    registrar_predictor("lgbm_sin_lags", _joblib("lgbm_sin_lags"), lambda uso: _ruta_ok("lgbm_sin_lags", uso), publico=False)
    registrar_predictor("gru", _fabrica_gru, _con_torch("gru"))
    registrar_predictor("tcn", _fabrica_tcn, _con_torch("tcn"))
    registrar_predictor("chronos2", lambda uso: PredictorChronos2(uso), _disp_chronos)
    registrar_predictor("ensamble", _fabrica_ensamble, _disp_ensamble)


registrar_todos()
