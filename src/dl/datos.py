"""Datos secuenciales para las redes (plan de la Parte II, S6-T1).

Una muestra por día ``d`` emitido a las 00:00:
  - ``hist`` (336, 2): las 336 horas anteriores a ``d``; canal 0 = ``log1p(cnt)`` estandarizado (0 si falta) y
    canal 1 = máscara (1 si había dato). Solo horas estrictamente anteriores a ``d`` 00:00.
  - ``fut_num`` (24, 4): clima de las 24 horas de ``d`` (``temp_c``, ``atemp_c``, ``hum_pct``, ``windspeed_kmh``) estandarizado.
  - ``fut_cat`` (24, 9): categóricas enteras para embeddings, en el orden de ``CATEGORICAS``.
  - ``y`` (24,) y ``y_mask`` (24,): ``log1p(cnt)`` de las 24 horas (0 donde falta, con máscara 0).

Protocolo por fold de ``get_cv(gap=24)``: cada fold valida 1 460 horas, que no son múltiplo de 24, así que un fold
puede empezar o terminar a mitad de día. Los días de validación son los que tienen al menos una hora en el fold:
se predice el día completo y ``a_oof`` conserva solo las horas del fold. Los días de entrenamiento son los que tienen
sus 24 horas anteriores o iguales a la última hora de train del fold (los días cortados por el gap no se usan).

Control de fuga: el escalado se ajusta solo con los días de entrenamiento del fold; ``casual``, ``registered`` e
``instant`` nunca son entradas (``assert``); el early stopping usa el último 10 % cronológico de los días de train.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config.config import CONFIG
from src.data_loader import load_data
from src.evaluate import COLUMNAS_OOF, get_cv
from src.predict import ESCALAS

VENTANA_HIST = 336
HORAS_DIA = 24
NUMERICAS = ["temp_c", "atemp_c", "hum_pct", "windspeed_kmh"]
CATEGORICAS = ["hr", "weekday", "weathersit", "hr_workingday", "holiday", "workingday", "season", "mnth", "yr"]
# Tamaño del vocabulario de cada categórica (para ``nn.Embedding``); weathersit 4 -> 3, índices 0-2
CARDINALIDADES = {"hr": 24, "weekday": 7, "weathersit": 3, "hr_workingday": 48, "holiday": 2,
                  "workingday": 2, "season": 4, "mnth": 12, "yr": 2}
PROHIBIDAS = {"casual", "registered", "instant"}
assert not ((set(NUMERICAS) | set(CATEGORICAS)) & PROHIBIDAS)


@lru_cache(maxsize=1)
def _tabla_cacheada() -> pd.DataFrame:
    df = load_data()
    t = pd.DataFrame(index=df.index)
    t["cnt"] = df["cnt"]
    t["clima_imputado"] = df["temp"].isna()
    cols = ["temp", "atemp", "hum", "windspeed"]
    clima = df[cols].interpolate(method="time", limit_direction="both")  # igual que servicio.datos_dia
    wsit = df["weathersit"].interpolate(method="time", limit_direction="both").round().clip(1, 4)
    t["temp_c"] = clima["temp"] * ESCALAS["temp"]
    t["atemp_c"] = clima["atemp"] * ESCALAS["atemp"]
    t["hum_pct"] = clima["hum"] * ESCALAS["hum"]
    t["windspeed_kmh"] = clima["windspeed"] * ESCALAS["windspeed"]
    t["weathersit_raw"] = wsit
    t["hr"] = df["hr"]
    t["weekday"] = df["weekday"]
    t["weathersit"] = wsit.clip(upper=3).astype(int) - 1          # 1-3 -> 0-2 (el 4 se fusiona con el 3)
    t["hr_workingday"] = df["hr"] * 2 + df["workingday"]
    for c in ("holiday", "workingday", "yr"):
        t[c] = df[c]
    t["season"] = df["season"] - 1                                  # 1-4 -> 0-3
    t["mnth"] = df["mnth"] - 1                                      # 1-12 -> 0-11
    for c, n in CARDINALIDADES.items():
        assert t[c].between(0, n - 1).all(), f"{c} fuera de rango"
    assert not (set(t.columns) & PROHIBIDAS)
    return t


def tabla_horaria() -> pd.DataFrame:
    """Tabla horaria continua 2011-2012 (17 544 filas): ``cnt`` (NaN en las 165 horas ausentes), clima interpolado
    en el tiempo como ``servicio.datos_dia`` (``clima_imputado`` marca esas horas), ``weathersit_raw`` (1-4, interpolado
    y redondeado) y las categóricas ya como índices de embedding. Cacheada: devuelve una copia."""
    return _tabla_cacheada().copy()


def _arrays(tabla: pd.DataFrame) -> dict:
    cnt = tabla["cnt"].to_numpy(dtype=float)
    return {"logc": np.log1p(cnt), "obs": ~np.isnan(cnt),
            "num": tabla[NUMERICAS].to_numpy(dtype=float),
            "cat": tabla[CATEGORICAS].to_numpy(dtype=np.int64)}


def _pos(tabla: pd.DataFrame, dia) -> int:
    d = pd.Timestamp(dia).normalize()
    i = tabla.index.get_loc(d)
    assert tabla.index[i + HORAS_DIA - 1] == d + pd.Timedelta(hours=23), "tabla discontinua"
    return i


class EscaladorFold:
    """Media y desviación de las numéricas del futuro y del canal de historial, ajustadas SOLO con los días de train.

    Las del historial se calculan sobre las horas con dato de esos días (equivale a ``log1p`` del target de train).
    """

    def __init__(self):
        self.media_num = self.std_num = self.media_hist = self.std_hist = None

    def fit(self, dias_train, tabla: pd.DataFrame = None) -> "EscaladorFold":
        tabla = tabla_horaria() if tabla is None else tabla
        a = _arrays(tabla)
        idx = np.concatenate([np.arange(_pos(tabla, d), _pos(tabla, d) + HORAS_DIA) for d in pd.DatetimeIndex(dias_train)])
        self.media_num, self.std_num = a["num"][idx].mean(0), a["num"][idx].std(0)
        obs = a["obs"][idx]
        self.media_hist, self.std_hist = float(a["logc"][idx][obs].mean()), float(a["logc"][idx][obs].std())
        self.std_num = np.where(self.std_num > 0, self.std_num, 1.0)
        self.std_hist = self.std_hist if self.std_hist > 0 else 1.0
        return self

    @property
    def parametros(self) -> dict:
        return {"media_num": self.media_num, "std_num": self.std_num, "media_hist": self.media_hist, "std_hist": self.std_hist}

    def transform(self, dias, tabla: pd.DataFrame = None) -> dict:
        """Tensores de las muestras de ``dias`` (``DatetimeIndex``); no aprende nada."""
        assert self.media_num is not None, "llame a fit antes de transform"
        tabla = tabla_horaria() if tabla is None else tabla
        a = _arrays(tabla)
        dias = pd.DatetimeIndex(dias)
        n = len(dias)
        hist = np.zeros((n, VENTANA_HIST, 2), np.float32)
        fnum = np.zeros((n, HORAS_DIA, len(NUMERICAS)), np.float32)
        fcat = np.zeros((n, HORAS_DIA, len(CATEGORICAS)), np.int64)
        y = np.zeros((n, HORAS_DIA), np.float32)
        ym = np.zeros((n, HORAS_DIA), np.float32)
        for j, d in enumerate(dias):
            i0 = _pos(tabla, d)
            lo = max(i0 - VENTANA_HIST, 0)
            if i0 > lo:
                assert tabla.index[lo:i0].max() < d, "el historial contiene horas del día a pronosticar o posteriores"
                obs = a["obs"][lo:i0]
                z = np.where(obs, (a["logc"][lo:i0] - self.media_hist) / self.std_hist, 0.0)
                hist[j, VENTANA_HIST - (i0 - lo):, 0] = z
                hist[j, VENTANA_HIST - (i0 - lo):, 1] = obs
            sl = slice(i0, i0 + HORAS_DIA)
            fnum[j] = (a["num"][sl] - self.media_num) / self.std_num
            fcat[j] = a["cat"][sl]
            y[j] = np.where(a["obs"][sl], a["logc"][sl], 0.0)
            ym[j] = a["obs"][sl]
        return {"hist": torch.from_numpy(hist), "fut_num": torch.from_numpy(fnum), "fut_cat": torch.from_numpy(fcat),
                "y": torch.from_numpy(y), "y_mask": torch.from_numpy(ym)}


def dias_fold(X, y, k: int):
    """``(dias_train, dias_val)`` (``DatetimeIndex`` de fechas) del fold ``k`` (1-5) de ``get_cv(gap=24)``.

    ``X``, ``y`` = ``separar_xy(train)`` (13 003 horas). Validación: días con al menos una hora en el fold (el primero
    y el último pueden estar cortados). Entrenamiento: días con las 24 horas <= última hora de train del fold y con
    algún dato de demanda.
    """
    assert isinstance(X.index, pd.DatetimeIndex) and X.index.is_monotonic_increasing
    assert not (set(X.columns) & PROHIBIDAS), "X contiene columnas prohibidas"
    splits = list(get_cv(gap=CONFIG["lgbm"]["gap_con_lags"]).split(X))
    assert 1 <= k <= len(splits), f"k debe estar entre 1 y {len(splits)}"
    i_tr, i_va = splits[k - 1]
    ultima_train = X.index[i_tr[-1]]
    assert ultima_train < X.index[i_va[0]]
    tabla = _tabla_cacheada()
    dias = tabla.index[::HORAS_DIA]
    con_dato = tabla["cnt"].notna().groupby(tabla.index.normalize()).any().reindex(dias).to_numpy()
    dias_train = dias[((dias + pd.Timedelta(hours=23)) <= ultima_train) & con_dato]
    dias_val = pd.DatetimeIndex(X.index[i_va].normalize().unique())
    assert dias_train.max() < dias_val.min()
    return dias_train, dias_val


def separar_early_stopping(dias_train, frac: float = 0.1):
    """Último ``frac`` cronológico de ``dias_train`` como validación interna: devuelve ``(dias_fit, dias_es)``.

    Nunca usa el fold de validación (solo recibe días de train del fold).
    """
    dias_train = pd.DatetimeIndex(dias_train).sort_values()
    n_es = max(1, int(round(len(dias_train) * frac)))
    return dias_train[:-n_es], dias_train[-n_es:]


class DatosDia(Dataset):
    """``Dataset`` simple sobre el diccionario de tensores de ``muestras``; cada elemento es un dict por día."""

    def __init__(self, tensores: dict, dias):
        self.tensores, self.dias = tensores, pd.DatetimeIndex(dias)
        assert all(len(v) == len(self.dias) for v in tensores.values())

    def __len__(self):
        return len(self.dias)

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.tensores.items()}


def muestras(dias, escalador: EscaladorFold, tabla: pd.DataFrame = None):
    """Tensores de ``dias`` escalados con ``escalador`` (ya ajustado). Devuelve ``(dict de tensores, DatosDia)``."""
    t = escalador.transform(dias, tabla)
    return t, DatosDia(t, dias)


def a_oof(pred_log_por_dia, dias_val, k: int, X, y, modelo: str) -> pd.DataFrame:
    """OOF del fold ``k`` con ``COLUMNAS_OOF``: conserva solo las horas del fold, ``expm1`` y recorta a >= 0.

    ``pred_log_por_dia``: array ``(n_dias, 24)`` alineado con ``dias_val``, o dict ``{fecha: array de 24}`` (en
    ``log1p``). Concatenando los 5 folds se obtiene un OOF que cumple ``validar_oof``.
    """
    dias_val = pd.DatetimeIndex(dias_val)
    if isinstance(pred_log_por_dia, dict):
        pred = np.stack([np.asarray(pred_log_por_dia[pd.Timestamp(d)], float) for d in dias_val])
    else:
        pred = np.asarray(pred_log_por_dia, float)
    assert pred.shape == (len(dias_val), HORAS_DIA), f"forma {pred.shape} != {(len(dias_val), HORAS_DIA)}"
    _, i_va = list(get_cv(gap=CONFIG["lgbm"]["gap_con_lags"]).split(X))[k - 1]
    horas = X.index[i_va]
    fila = dias_val.get_indexer(horas.normalize())
    assert (fila >= 0).all(), "hay horas del fold en días que no están en dias_val"
    p = np.clip(np.expm1(pred[fila, horas.hour.to_numpy()]), 0, None)
    return pd.DataFrame({"fecha_hora": horas, "fold": k, "y_true": np.asarray(y, float)[i_va],
                         "pred": p, "modelo": modelo})[COLUMNAS_OOF]
