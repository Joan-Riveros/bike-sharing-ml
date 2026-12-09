"""Bucle de entrenamiento de las redes por fold de ``get_cv(gap=24)`` (plan de la Parte II, S6-T2 y S6-T3).

Pérdida MSE enmascarada sobre ``log1p``; Adam; early stopping con el último 10 % cronológico de los días de train del
fold (``separar_early_stopping``), nunca con el fold de validación; se restaura el mejor estado. El escalador se ajusta
solo con los días de ajuste. Las semillas fijan ``torch``, ``numpy`` y ``random``. La clave ``arquitectura`` de la
configuración (``"gru"`` o ``"tcn"``) elige la red; el resto del bucle es el mismo.
"""
import copy
import random
import time

import numpy as np
import pandas as pd
import torch

from src.data_loader import load_data, separar_xy, temporal_split
from src.dl import datos as dd
from src.dl.modelos import GRUDemanda, TCNDemanda, perdida_enmascarada
from src.evaluate import COLUMNAS_OOF

CONFIG_GRU = {
    "arquitectura": "gru", "hidden": 64, "dropout_entrada": 0.1, "dim_cabeza": 64, "dropout_cabeza": 0.1,
    "usar_historial": True, "lr": 1e-3, "weight_decay": 1e-4, "batch": 32, "max_epocas": 200, "paciencia": 15,
    "frac_es": 0.1, "hilos": 8, "excluir_categoricas": ["yr"],  # el año 1 no existe en el train del fold 3: su embedding quedaría sin entrenar
}
CONFIG_TCN = {
    **CONFIG_GRU, "arquitectura": "tcn", "canales": 32, "kernel": 3, "dilataciones": [1, 2, 4, 8, 16, 32, 64],
    "dropout_bloque": 0.1,
}
_CLAVES_MODELO = ("hidden", "dropout_entrada", "dim_cabeza", "dropout_cabeza", "usar_historial", "excluir_categoricas")
_CLAVES_TCN = ("canales", "kernel", "dilataciones", "dropout_bloque")
ARQUITECTURAS = {"gru": GRUDemanda, "tcn": TCNDemanda}


def crear_modelo(config: dict, sesgo_inicial: float = 0.0):
    """Instancia la red que indica ``config["arquitectura"]`` (``"gru"`` por defecto) con sus parámetros de la config."""
    arq = config.get("arquitectura", "gru")
    assert arq in ARQUITECTURAS, f"arquitectura desconocida: {arq}"
    claves = _CLAVES_MODELO + (_CLAVES_TCN if arq == "tcn" else ())
    return ARQUITECTURAS[arq](**{k: config[k] for k in claves}, sesgo_inicial=sesgo_inicial)
_CACHE = {}


def fijar_semilla(semilla: int) -> None:
    """Fija ``random``, ``numpy`` y ``torch`` (CPU)."""
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)


def datos_train():
    """``(X, y)`` de train con target (13 003 horas), cacheado. Nunca toca el test."""
    if "Xy" not in _CACHE:
        _CACHE["Xy"] = separar_xy(temporal_split(load_data())[0])
    return _CACHE["Xy"]


def preparar_fold(k: int, frac_es: float = 0.1) -> dict:
    """Separa los días del fold ``k``: ``dias_fit``, ``dias_es`` (último ``frac_es`` de train) y ``dias_val``."""
    X, y = datos_train()
    dias_train, dias_val = dd.dias_fold(X, y, k)
    dias_fit, dias_es = dd.separar_early_stopping(dias_train, frac_es)
    assert dias_es.max() < dias_val.min() and dias_fit.max() < dias_es.min(), "el early stopping debe ser anterior a la validación"
    return {"dias_train": dias_train, "dias_fit": dias_fit, "dias_es": dias_es, "dias_val": dias_val}


def _pasos(t: dict, idx) -> tuple:
    return t["hist"][idx], t["fut_num"][idx], t["fut_cat"][idx]


@torch.no_grad()
def predecir(modelo, t: dict, lote: int = 256) -> torch.Tensor:
    """Predicción ``(n, 24)`` en ``log1p`` en modo evaluación (sin dropout), por lotes."""
    modelo.eval()
    n = len(t["y"])
    return torch.cat([modelo(*_pasos(t, slice(i, i + lote))) for i in range(0, n, lote)])


def entrenar_red(t_fit: dict, t_es: dict, config: dict, semilla: int, verbose: bool = False):
    """Entrena una red con ``t_fit`` y para por early stopping sobre ``t_es``; restaura el mejor estado.

    Devuelve ``(modelo, info)``: ``info`` tiene ``perdida_fit`` y ``perdida_es`` por época, ``mejor_epoca`` (1 = primera),
    ``epocas`` ejecutadas y ``segundos``. Solo usa los tensores recibidos.
    """
    fijar_semilla(semilla)
    mu = float((t_fit["y"] * t_fit["y_mask"]).sum() / t_fit["y_mask"].sum())
    modelo = crear_modelo(config, mu)
    opt = torch.optim.Adam(modelo.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    gen = torch.Generator().manual_seed(semilla)
    n, b = len(t_fit["y"]), config["batch"]
    mejor, mejor_estado, mejor_ep, sin_mejora = float("inf"), None, 0, 0
    h_fit, h_es = [], []
    t0 = time.perf_counter()
    for ep in range(1, config["max_epocas"] + 1):
        modelo.train()
        orden = torch.randperm(n, generator=gen)
        acum, peso = 0.0, 0.0
        for i in range(0, n, b):
            idx = orden[i:i + b]
            opt.zero_grad()
            perd = perdida_enmascarada(modelo(*_pasos(t_fit, idx)), t_fit["y"][idx], t_fit["y_mask"][idx])
            perd.backward()
            opt.step()
            m = float(t_fit["y_mask"][idx].sum())
            acum, peso = acum + float(perd.detach()) * m, peso + m
        perd_es = float(perdida_enmascarada(predecir(modelo, t_es), t_es["y"], t_es["y_mask"]))
        h_fit.append(acum / peso)
        h_es.append(perd_es)
        if perd_es < mejor - 1e-7:
            mejor, mejor_ep, sin_mejora = perd_es, ep, 0
            mejor_estado = copy.deepcopy(modelo.state_dict())
        else:
            sin_mejora += 1
        if verbose and ep % 10 == 0:
            print(f"  ep {ep}: fit {h_fit[-1]:.4f} | es {perd_es:.4f} | mejor ep {mejor_ep}")
        if sin_mejora >= config["paciencia"]:
            break
    modelo.load_state_dict(mejor_estado)
    modelo.eval()
    return modelo, {"perdida_fit": h_fit, "perdida_es": h_es, "mejor_epoca": mejor_ep, "epocas": len(h_fit),
                    "segundos": time.perf_counter() - t0}


def entrenar_fold(k: int, semilla: int, config: dict, verbose: bool = False) -> dict:
    """Entrena en el fold ``k`` y predice sus días de validación. Devuelve ``pred_log`` (n_dias_val, 24), el modelo,
    el escalador, los días usados e ``info`` del entrenamiento (más ``segundos_inferencia``)."""
    torch.set_num_threads(config.get("hilos", 8))
    f = preparar_fold(k, config["frac_es"])
    esc = dd.EscaladorFold().fit(f["dias_fit"])
    t_fit, _ = dd.muestras(f["dias_fit"], esc)
    t_es, _ = dd.muestras(f["dias_es"], esc)
    t_val, _ = dd.muestras(f["dias_val"], esc)
    modelo, info = entrenar_red(t_fit, t_es, config, semilla, verbose)
    t0 = time.perf_counter()
    pred = predecir(modelo, t_val).numpy()
    info["segundos_inferencia"] = time.perf_counter() - t0
    return {"pred_log": pred, "modelo": modelo, "escalador": esc, "info": info, **f}


def entrenar_y_predecir_fold(k: int, semilla: int, config: dict) -> np.ndarray:
    """Predicción ``(n_dias_val, 24)`` en ``log1p`` de una semilla en el fold ``k`` (1-5)."""
    return entrenar_fold(k, semilla, config)["pred_log"]


def oof_modelo(config: dict, semillas, nombre: str, verbose: bool = True):
    """OOF de los 5 folds promediando en escala log las ``semillas``.

    Devuelve ``(oof, oof_semillas, detalle)``: ``oof`` (``COLUMNAS_OOF``, ``modelo=nombre``), ``oof_semillas`` (dict
    ``semilla -> OOF`` de esa semilla sola) y ``detalle`` (lista de dicts con la ``info`` de cada fold y semilla).
    """
    X, y = datos_train()
    por_semilla = {s: [] for s in semillas}
    prom, detalle = {}, []
    for k in range(1, 6):
        preds = []
        for s in semillas:
            r = entrenar_fold(k, s, config)
            preds.append(r["pred_log"])
            por_semilla[s].append(dd.a_oof(r["pred_log"], r["dias_val"], k, X, y, f"{nombre}_s{s}"))
            detalle.append({"fold": k, "semilla": s, "n_fit": len(r["dias_fit"]), "n_es": len(r["dias_es"]),
                            "n_val": len(r["dias_val"]), **r["info"]})
            if verbose:
                i = r["info"]
                print(f"  fold {k} semilla {s}: {i['epocas']} épocas (mejor {i['mejor_epoca']}), {i['segundos']:.0f} s", flush=True)
        prom[k] = (np.mean(preds, axis=0), r["dias_val"])
    oof = pd.concat([dd.a_oof(p, d, k, X, y, nombre) for k, (p, d) in prom.items()], ignore_index=True)[COLUMNAS_OOF]
    oof_s = {s: pd.concat(v, ignore_index=True) for s, v in por_semilla.items()}
    return oof, oof_s, detalle


VARIANTES = {
    "gru": {**CONFIG_GRU},
    "gru_sin_hist": {**CONFIG_GRU, "usar_historial": False},
    "gru_con_yr": {**CONFIG_GRU, "excluir_categoricas": []},
    "tcn": {**CONFIG_TCN, "excluir_categoricas": []},          # S6-T3: misma configuración que gru_con_yr (la GRU de referencia)
    "tcn_sin_yr": {**CONFIG_TCN},                              # opcional: comparable con gru (sin yr)
}
SEMILLAS = (1, 2, 3)


def correr_variante(nombre: str, config: dict, semillas=SEMILLAS, dir_detalle=None, tarea: str = "S6-T2") -> dict:
    """Entrena una variante en los 5 folds, guarda su OOF (``guardar_oof``) y el detalle por semilla y fold en JSON.

    Escribe ``reports/oof/<nombre>.csv`` y ``reports/parte2/<tarea>_detalle_<nombre>.json`` (curvas de pérdida, épocas,
    tiempos y RMSLE por fold de cada semilla por separado). Devuelve el detalle.
    """
    import json
    from config.config import CONFIG
    from src.evaluate import guardar_oof, metricas_oof

    X, y = datos_train()
    oof, oof_s, detalle = oof_modelo(config, semillas, nombre)
    guardar_oof(oof, X, y)
    por_semilla = {str(s): metricas_oof(o)["rmsle"].round(6).tolist() for s, o in oof_s.items()}
    salida = {"nombre": nombre, "config": config, "semillas": list(semillas), "rmsle_fold_semilla": por_semilla,
              "rmsle_fold_promedio": metricas_oof(oof)["rmsle"].round(6).tolist(),
              "segundos_entrenamiento_total": sum(d["segundos"] for d in detalle),
              "segundos_inferencia_total": sum(d["segundos_inferencia"] for d in detalle), "detalle": detalle}
    ruta = (dir_detalle or CONFIG["dir_reports"] / "parte2") / f"{tarea}_detalle_{nombre}.json"
    ruta.write_text(json.dumps(salida, indent=1), encoding="utf-8")
    return salida
