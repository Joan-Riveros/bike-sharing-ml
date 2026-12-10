"""Inferencia día a día de las redes (S6-T7b): del esquema de ``servicio`` (pronóstico + historial) a los tensores de ``datos.py``.

``tensores_dia`` arma la muestra de UN día a partir de las entradas del contrato de predictores (``pronostico``,
``historial_cnt``, ``feriado``) en vez de leer la tabla del dataset, así que sirve igual para días encadenados
(historial con predicciones) y para fechas fuera del dataset. Con los mismos datos da exactamente los tensores de
``EscaladorFold.transform`` (hay una prueba).

``RedesDia`` agrupa una o varias semillas de la misma arquitectura (más el escalador con el que se entrenaron) y
promedia sus salidas en escala ``log1p``, igual que los OOF de S6-T2 y S6-T3.

Este módulo importa torch: ``servicio`` solo lo importa cuando se pide un predictor de redes.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config.config import CONFIG
from src import predict
from src.dl import datos as dd
from src.dl import embeddings as em
from src.dl.entrenar import VARIANTES, crear_modelo, entrenar_red

RUTA_TCN = CONFIG["dir_models"] / "dl" / "tcn.pt"
RUTA_GRU = em.RUTA_PT
HASTA_EVALUACION = em.ULTIMO_DIA_TRAIN


def tensores_dia(escalador: dd.EscaladorFold, fecha, pronostico: pd.DataFrame, historial_cnt: pd.Series, feriado: bool) -> dict:
    """Tensores (lote de 1) para predecir ``fecha`` emitido a las 00:00: ``hist``, ``fut_num`` y ``fut_cat``.

    Valida el pronóstico con ``predict.validar_pronostico`` y exige historial estrictamente anterior al día.
    """
    fecha = pd.Timestamp(fecha).normalize()
    p = predict.validar_pronostico(pronostico)
    if not isinstance(historial_cnt.index, pd.DatetimeIndex):
        raise ValueError("el historial debe tener un DatetimeIndex horario")
    if len(historial_cnt) and historial_cnt.index.max() >= fecha:
        raise ValueError("el historial contiene horas del día a pronosticar o posteriores (no se permiten datos del futuro)")
    h = historial_cnt[~historial_cnt.index.duplicated()]
    idx = pd.date_range(fecha - pd.Timedelta(hours=dd.VENTANA_HIST), periods=dd.VENTANA_HIST, freq="h")
    v = h.reindex(idx).to_numpy(dtype=float)
    obs = ~np.isnan(v)
    z = np.where(obs, (np.log1p(np.where(obs, v, 0.0)) - escalador.media_hist) / escalador.std_hist, 0.0)
    hist = np.stack([z, obs.astype(float)], axis=1)[None].astype(np.float32)

    num = p[dd.NUMERICAS].to_numpy(dtype=float)
    fut_num = ((num - escalador.media_num) / escalador.std_num)[None].astype(np.float32)

    hr = p["hr"].to_numpy()
    weekday = (fecha.dayofweek + 1) % 7                          # 0 = domingo, como hour.csv
    laborable = int(weekday in range(1, 6) and not feriado)
    cols = {"hr": hr, "weekday": np.full(24, weekday), "weathersit": p["weathersit"].to_numpy().clip(max=3) - 1,
            "hr_workingday": hr * 2 + laborable, "holiday": np.full(24, int(bool(feriado))),
            "workingday": np.full(24, laborable), "season": np.full(24, predict.estacion(fecha) - 1),
            "mnth": np.full(24, fecha.month - 1), "yr": np.full(24, min(max(fecha.year - 2011, 0), 1))}
    fut_cat = np.stack([cols[c] for c in dd.CATEGORICAS], axis=1)[None].astype(np.int64)
    return {"hist": torch.from_numpy(hist), "fut_num": torch.from_numpy(fut_num), "fut_cat": torch.from_numpy(fut_cat)}


class RedesDia:
    """Una o varias redes de la misma arquitectura con un escalador compartido; promedia en ``log1p``."""

    def __init__(self, modelos: list, escalador: dd.EscaladorFold, info: dict = None):
        assert modelos, "se necesita al menos una red"
        self.modelos, self.escalador, self.info = [m.eval() for m in modelos], escalador, info or {}

    @torch.no_grad()
    def predecir_log(self, fecha, pronostico, historial_cnt, feriado: bool) -> np.ndarray:
        """Predicción (24,) en ``log1p``: promedio de las semillas."""
        t = tensores_dia(self.escalador, fecha, pronostico, historial_cnt, feriado)
        return np.mean([m(t["hist"], t["fut_num"], t["fut_cat"])[0].numpy() for m in self.modelos], axis=0)


def _escalador_de(e: dict) -> dd.EscaladorFold:
    esc = dd.EscaladorFold()
    esc.media_num, esc.std_num = np.asarray(e["media_num"], float), np.asarray(e["std_num"], float)
    esc.media_hist, esc.std_hist = float(e["media_hist"]), float(e["std_hist"])
    return esc


def entrenar_tcn_completa(semillas=(1, 2, 3), hasta=HASTA_EVALUACION, ruta=RUTA_TCN, config: dict = None, verbose: bool = False) -> dict:
    """Entrena la TCN de S6-T3 con TODOS los días de train hasta ``hasta`` (una red por semilla) y guarda el paquete.

    Early stopping con el último 10 % cronológico de esos días; el escalador se ajusta solo con los días de ajuste (igual
    que ``embeddings.entrenar_gru_completa``). El paquete (``torch.save``) lleva ``states`` (uno por semilla), ``config``,
    ``semillas``, ``escalador`` e ``info`` por semilla. Devuelve ese paquete.
    """
    config = {**VARIANTES["tcn"]} if config is None else config
    torch.set_num_threads(min(int(config.get("hilos", 8)), 8))
    tabla = dd.tabla_horaria()
    dias_train = em.dias_entrenamiento(hasta, tabla)
    assert dias_train.max() <= pd.Timestamp(hasta)
    dias_fit, dias_es = dd.separar_early_stopping(dias_train, config["frac_es"])
    esc = dd.EscaladorFold().fit(dias_fit, tabla)
    t_fit, _ = dd.muestras(dias_fit, esc, tabla)
    t_es, _ = dd.muestras(dias_es, esc, tabla)
    estados, infos = [], []
    for s in semillas:
        modelo, info = entrenar_red(t_fit, t_es, config, s, verbose)
        estados.append({k: v.clone() for k, v in modelo.state_dict().items()})
        infos.append({"semilla": s, "epocas": info["epocas"], "mejor_epoca": info["mejor_epoca"], "segundos": round(info["segundos"], 1),
                      "perdida_es": float(info["perdida_es"][info["mejor_epoca"] - 1])})
        print(f"  tcn semilla {s}: {info['epocas']} épocas (mejor {info['mejor_epoca']}), {info['segundos']:.0f} s", flush=True)
    paquete = {"states": estados, "config": config, "semillas": list(semillas), "info": infos,
               "n_fit": len(dias_fit), "n_es": len(dias_es), "hasta": str(pd.Timestamp(hasta).date()),
               "escalador": {k: np.asarray(v).tolist() for k, v in esc.parametros.items()}}
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    torch.save(paquete, ruta)
    return paquete


def cargar_tcn(ruta=RUTA_TCN) -> RedesDia:
    """Carga ``models/dl/tcn.pt`` (3 semillas) como ``RedesDia``."""
    d = torch.load(ruta, map_location="cpu", weights_only=True)
    modelos = []
    for st in d["states"]:
        m = crear_modelo(d["config"])
        m.load_state_dict(st)
        modelos.append(m)
    return RedesDia(modelos, _escalador_de(d["escalador"]), {"semillas": d["semillas"], "hasta": d["hasta"]})


def gru_reutilizable(ruta=RUTA_GRU) -> tuple:
    """``(ok, motivo)``: ``True`` si ``gru_embeddings.pt`` es la ``gru_con_yr`` de la ficha 27 entrenada hasta 2012-06-30."""
    ruta = Path(ruta)
    if not ruta.exists():
        return False, f"no existe {ruta}"
    d = torch.load(ruta, map_location="cpu", weights_only=True)
    ref = VARIANTES["gru_con_yr"]
    dif = [k for k in ("arquitectura", "hidden", "dropout_entrada", "dim_cabeza", "dropout_cabeza", "usar_historial", "lr", "weight_decay",
                       "batch", "max_epocas", "paciencia", "frac_es", "excluir_categoricas") if d["config"].get(k) != ref[k]]
    if dif:
        return False, f"la configuración guardada difiere de gru_con_yr en {dif}"
    if d["info"].get("hasta") != str(HASTA_EVALUACION.date()):
        return False, f"entrenada hasta {d['info'].get('hasta')}, no hasta {HASTA_EVALUACION.date()}"
    return True, f"semilla {d['semilla']}, hasta {d['info']['hasta']}"


def cargar_gru_redes(ruta=RUTA_GRU) -> RedesDia:
    """La GRU de ``gru_embeddings.pt`` como ``RedesDia`` (una semilla)."""
    m = em.cargar_gru(ruta)
    return RedesDia([m], m.escalador, {"hasta": m.info.get("hasta")})
