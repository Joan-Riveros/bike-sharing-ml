"""Ensamble en escala log de predictores a partir de sus OOF (S6-T5, ficha 30).

Todo se calcula sobre ``reports/oof/<modelo>.csv`` (contrato OOF, plan Parte II §3.3): no se reentrena nada.
La combinación es ``expm1(sum_i w_i * log1p(pred_i))`` con pesos ``w_i >= 0`` que suman 1.

Los pesos anidados (``pesos_anidados``) evitan evaluar un fold con pesos que lo vieron: los del fold ``k`` se eligen
con los folds ``1..k-1`` (el fold 1 usa pesos iguales).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.evaluate import COLUMNAS_OOF, cargar_oof, rmsle

CLAVE = ["fecha_hora", "fold"]


def alinear_oof(nombres, oofs=None) -> dict:
    """Devuelve ``{nombre: OOF}`` ordenados por ``(fecha_hora, fold)`` tras comprobar que todas las filas coinciden.

    ``oofs`` es un diccionario opcional ``{nombre: DataFrame}``; si falta un nombre se lee con ``cargar_oof``.
    Lanza ``AssertionError`` si difieren las claves ``(fecha_hora, fold)`` o ``y_true`` entre modelos.
    """
    oofs = {} if oofs is None else oofs
    salida = {}
    for n in nombres:
        o = oofs[n] if n in oofs else cargar_oof(n)
        salida[n] = o.sort_values(CLAVE).reset_index(drop=True)
    ref = salida[nombres[0]]
    for n in nombres[1:]:
        o = salida[n]
        assert len(o) == len(ref), f"{n}: {len(o)} filas y {nombres[0]}: {len(ref)}"
        assert (o["fecha_hora"].to_numpy() == ref["fecha_hora"].to_numpy()).all(), f"{n}: fecha_hora distinta"
        assert (o["fold"].to_numpy() == ref["fold"].to_numpy()).all(), f"{n}: fold distinto"
        assert np.allclose(o["y_true"], ref["y_true"], equal_nan=True), f"{n}: y_true distinto"
    return salida


def matriz_log(oofs_alineados: dict, nombres) -> np.ndarray:
    """Matriz ``(n_filas, n_modelos)`` con ``log1p(pred)`` (recortada a >= 0) en el orden de ``nombres``."""
    return np.column_stack([np.log1p(np.clip(oofs_alineados[n]["pred"].to_numpy(dtype=float), 0, None)) for n in nombres])


def pesos_iguales(m: int) -> np.ndarray:
    return np.full(m, 1.0 / m)


def combinar_log(logs: np.ndarray, pesos) -> np.ndarray:
    """``expm1(logs @ pesos)`` en bicicletas. Exige pesos >= 0 que suman 1."""
    w = np.asarray(pesos, dtype=float)
    assert (w >= -1e-12).all() and abs(w.sum() - 1.0) < 1e-9, f"pesos invalidos: {w}"
    return np.expm1(np.asarray(logs, dtype=float) @ w)


def ajustar_pesos(logs: np.ndarray, y_log: np.ndarray) -> np.ndarray:
    """Pesos >= 0 que suman 1 y minimizan el RMSLE (error cuadrático en log) sobre las filas dadas."""
    logs = np.asarray(logs, dtype=float)
    y_log = np.asarray(y_log, dtype=float)
    m = logs.shape[1]
    if m == 1:
        return np.ones(1)
    res = minimize(lambda w: np.mean((logs @ w - y_log) ** 2), pesos_iguales(m), method="SLSQP",
                   bounds=[(0.0, 1.0)] * m, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   options={"ftol": 1e-12, "maxiter": 500})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def pesos_anidados(logs: np.ndarray, y_log: np.ndarray, folds) -> dict:
    """Pesos por fold ``{k: w_k}``: los del fold ``k`` se ajustan solo con las filas de los folds ``1..k-1``.

    El fold 1 (sin folds previos) usa pesos iguales. Las filas de ``k`` y posteriores no se usan: es lo que
    garantiza que ningún fold se evalúe con pesos que lo vieron.
    """
    folds = np.asarray(folds)
    m = np.asarray(logs).shape[1]
    pesos = {}
    for k in sorted(np.unique(folds)):
        previas = folds < k
        pesos[int(k)] = pesos_iguales(m) if not previas.any() else ajustar_pesos(np.asarray(logs)[previas], np.asarray(y_log)[previas])
    return pesos


def combinar_anidado(logs: np.ndarray, y_log: np.ndarray, folds) -> tuple:
    """Predicción (bicicletas) con pesos anidados por fold. Devuelve ``(pred, {fold: pesos})``."""
    folds = np.asarray(folds)
    logs = np.asarray(logs, dtype=float)
    pesos = pesos_anidados(logs, y_log, folds)
    pred = np.empty(len(folds))
    for k, w in pesos.items():
        i = folds == k
        pred[i] = combinar_log(logs[i], w)
    return pred, pesos


def armar_oof(base: pd.DataFrame, pred, modelo: str) -> pd.DataFrame:
    """DataFrame con ``COLUMNAS_OOF`` usando las filas de ``base`` (un OOF alineado) y la predicción dada."""
    out = base[["fecha_hora", "fold", "y_true"]].copy()
    out["pred"] = np.clip(np.asarray(pred, dtype=float), 0, None)
    out["modelo"] = modelo
    return out[COLUMNAS_OOF].reset_index(drop=True)


def rmsle_por_fold(oof: pd.DataFrame) -> np.ndarray:
    """RMSLE de cada fold (ordenado por fold) de un OOF."""
    return np.array([rmsle(g["y_true"], g["pred"]) for _, g in oof.sort_values(CLAVE).groupby("fold")])


def bootstrap_dif(oof_a: pd.DataFrame, oof_b: pd.DataFrame, n_rep: int = 2000, semilla: int = 42) -> tuple:
    """Diferencia de RMSLE global ``a - b`` remuestreando días. Devuelve ``(puntual, lo95, hi95, p_a_mejor)``.

    Negativo = ``a`` es mejor. Las dos tablas deben tener las mismas filas (se comprueba).
    """
    a = oof_a.set_index("fecha_hora").sort_index()
    b = oof_b.set_index("fecha_hora").sort_index()
    assert (a.index == b.index).all(), "los OOF no tienen las mismas filas"
    ea = (np.log1p(a["y_true"]) - np.log1p(a["pred"].clip(lower=0))) ** 2
    eb = (np.log1p(b["y_true"]) - np.log1p(b["pred"].clip(lower=0))) ** 2
    dias = a.index.normalize()
    sa = ea.groupby(dias).sum().to_numpy()
    sb = eb.groupby(dias).sum().to_numpy()
    n = ea.groupby(dias).size().to_numpy()
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, len(n), size=(n_rep, len(n)))
    nn = n[idx].sum(1)
    dif = np.sqrt(sa[idx].sum(1) / nn) - np.sqrt(sb[idx].sum(1) / nn)
    puntual = np.sqrt(sa.sum() / n.sum()) - np.sqrt(sb.sum() / n.sum())
    lo, hi = np.percentile(dif, [2.5, 97.5])
    return float(puntual), float(lo), float(hi), float((dif < 0).mean())
