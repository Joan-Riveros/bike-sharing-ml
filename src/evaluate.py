import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

from config.config import CONFIG

METRICAS = ["rmsle", "rmse", "mae", "r2"]


def _preparar(y_true, y_pred):
    """Convierte a arrays float, descarta pares con y_true NaN y recorta la predicción a >= 0."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    assert y_true.shape == y_pred.shape, f"formas distintas: {y_true.shape} vs {y_pred.shape}"
    valido = ~np.isnan(y_true)
    assert not np.isnan(y_pred[valido]).any(), "la predicción contiene NaN donde hay target"
    return y_true[valido], np.clip(y_pred[valido], 0, None)


def rmsle(y_true, y_pred) -> float:
    y_true, y_pred = _preparar(y_true, y_pred)
    return float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)))


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = _preparar(y_true, y_pred)
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = _preparar(y_true, y_pred)
    return float(mean_absolute_error(y_true, y_pred))


def r2(y_true, y_pred) -> float:
    y_true, y_pred = _preparar(y_true, y_pred)
    return float(r2_score(y_true, y_pred))


def calcular_metricas(y_true, y_pred) -> dict:
    return {"rmsle": rmsle(y_true, y_pred), "rmse": rmse(y_true, y_pred),
            "mae": mae(y_true, y_pred), "r2": r2(y_true, y_pred)}


def ajustar(pipeline, X, y, log_target: bool = True):
    """Ajusta el pipeline sobre ``log1p(y)`` (si ``log_target``) o sobre ``y``."""
    y = np.asarray(y, dtype=float)
    pipeline.fit(X, np.log1p(y) if log_target else y)
    return pipeline


def predecir_bicis(pipeline, X, log_target: bool = True) -> np.ndarray:
    """Predicción en bicicletas: revierte con ``expm1`` si el modelo se entrenó en log, y recorta a >= 0."""
    pred = np.asarray(pipeline.predict(X), dtype=float)
    if log_target:
        pred = np.expm1(pred)
    return np.clip(pred, 0, None)


def evaluar_pipeline(pipeline, X_tr, y_tr, X_te, y_te, nombre: str,
                     log_target: bool = True, verbose: bool = True) -> dict:
    """Ajusta con (X_tr, y_tr), predice (X_te) y devuelve un diccionario de métricas (estilo lab4).

    ``y_tr`` e ``y_te`` en bicicletas. No clona el pipeline: queda ajustado al terminar.
    Esta función es genérica: el notebook decide qué conjunto pasa como ``X_te``
    (validación hasta el Sprint 4; el test solo para el modelo final).
    """
    t0 = time.perf_counter()
    ajustar(pipeline, X_tr, y_tr, log_target)
    t_fit = time.perf_counter() - t0
    pred = predecir_bicis(pipeline, X_te, log_target)
    met = {"modelo": nombre, **calcular_metricas(y_te, pred), "t_fit_s": t_fit}
    if verbose:
        print(f"{nombre}: RMSLE={met['rmsle']:.4f} | RMSE={met['rmse']:.2f} | "
              f"MAE={met['mae']:.2f} | R2={met['r2']:.4f} | fit={t_fit:.1f}s")
    return met


def get_cv(n_splits=None, test_size=None, gap=None, max_train_size=None) -> TimeSeriesSplit:
    base = CONFIG["cv"]
    return TimeSeriesSplit(
        n_splits=base["n_splits"] if n_splits is None else n_splits,
        test_size=base["test_size"] if test_size is None else test_size,
        gap=base["gap"] if gap is None else gap,
        max_train_size=base["max_train_size"] if max_train_size is None else max_train_size,
    )


def validar_temporal(pipeline, X, y, nombre: str = "modelo", cv=None, log_target: bool = True):
    cv = get_cv() if cv is None else cv
    if isinstance(X.index, pd.DatetimeIndex):
        assert X.index.is_monotonic_increasing, "X debe estar en orden cronológico"
    y = np.asarray(y, dtype=float)
    filas = []
    for k, (i_tr, i_va) in enumerate(cv.split(X), start=1):
        assert i_tr.max() < i_va.min(), "el train de un fold debe ser anterior a su validación"
        modelo = clone(pipeline)
        ajustar(modelo, X.iloc[i_tr], y[i_tr], log_target)
        pred = predecir_bicis(modelo, X.iloc[i_va], log_target)
        fila = {"fold": k, "n_train": len(i_tr), "n_val": len(i_va)}
        if isinstance(X.index, pd.DatetimeIndex):
            fila.update(train_fin=X.index[i_tr[-1]], val_inicio=X.index[i_va[0]], val_fin=X.index[i_va[-1]])
        fila.update(calcular_metricas(y[i_va], pred))
        filas.append(fila)
    por_fold = pd.DataFrame(filas)
    resumen = {"modelo": nombre}
    for m in METRICAS:
        resumen[f"{m}_media"] = float(por_fold[m].mean())
        resumen[f"{m}_std"] = float(por_fold[m].std(ddof=1))
    return por_fold, resumen


# --- Contrato de predicciones fuera de muestra (OOF), plan de la Parte II §3.3 ---
COLUMNAS_OOF = ["fecha_hora", "fold", "y_true", "pred", "modelo"]
DIR_OOF = CONFIG["dir_reports"] / "oof"


def filas_validacion(X, y) -> pd.DataFrame:
    """Filas canónicas del protocolo: ``fecha_hora``, ``fold`` (1..k) e ``y_true`` de cada fold de ``get_cv(gap=24)``.

    ``X`` (índice ``DatetimeIndex``) e ``y`` son las filas de train con target. Es la referencia con la que se alinea
    cualquier modelo, sean pipelines de scikit-learn, redes o Chronos. Sobre las 13 003 horas de train da 7 300 filas.
    """
    assert isinstance(X.index, pd.DatetimeIndex) and X.index.is_monotonic_increasing, "X debe ser cronológico"
    y = np.asarray(y, dtype=float)
    partes = []
    for k, (i_tr, i_va) in enumerate(get_cv(gap=CONFIG["lgbm"]["gap_con_lags"]).split(X), start=1):
        partes.append(pd.DataFrame({"fecha_hora": X.index[i_va], "fold": k, "y_true": y[i_va]}))
    return pd.concat(partes, ignore_index=True)


def predicciones_oof(pipeline, X, y, modelo: str, log_target: bool = True) -> pd.DataFrame:
    """OOF de un pipeline tipo scikit-learn: clona y ajusta por fold (igual que ``validar_temporal``).

    Devuelve un DataFrame con ``COLUMNAS_OOF`` en el orden de ``filas_validacion``; ``pred`` está en bicicletas.
    """
    y = np.asarray(y, dtype=float)
    partes = []
    for k, (i_tr, i_va) in enumerate(get_cv(gap=CONFIG["lgbm"]["gap_con_lags"]).split(X), start=1):
        assert i_tr.max() < i_va.min(), "el train de un fold debe ser anterior a su validación"
        m = ajustar(clone(pipeline), X.iloc[i_tr], y[i_tr], log_target)
        partes.append(pd.DataFrame({"fecha_hora": X.index[i_va], "fold": k, "y_true": y[i_va],
                                    "pred": predecir_bicis(m, X.iloc[i_va], log_target), "modelo": modelo}))
    return pd.concat(partes, ignore_index=True)[COLUMNAS_OOF]


def validar_oof(df: pd.DataFrame, X, y) -> None:
    """Comprueba que ``df`` cumple el contrato OOF; lanza ``ValueError`` con el motivo si no.

    Exige: columnas exactas de ``COLUMNAS_OOF``; las mismas filas ``(fecha_hora, fold)`` que ``filas_validacion``;
    ``y_true`` idéntico; ``pred`` sin NaN ni negativos; un único valor en ``modelo``.
    """
    faltan, sobran = set(COLUMNAS_OOF) - set(df.columns), set(df.columns) - set(COLUMNAS_OOF)
    if faltan or sobran:
        raise ValueError(f"Columnas OOF incorrectas: faltan {sorted(faltan)}, sobran {sorted(sobran)}")
    ref = filas_validacion(X, y)
    if len(df) != len(ref):
        raise ValueError(f"El OOF tiene {len(df)} filas y el protocolo exige {len(ref)}")
    claves = pd.DataFrame({"fecha_hora": pd.to_datetime(df["fecha_hora"]), "fold": df["fold"].astype(int)})
    if claves.duplicated().any():
        raise ValueError("El OOF tiene filas (fecha_hora, fold) repetidas")
    unido = ref.merge(claves.assign(_pred=df["pred"].to_numpy(), _y=df["y_true"].to_numpy()),
                      on=["fecha_hora", "fold"], how="left")
    if unido["_y"].isna().any():
        raise ValueError(f"Las filas (fecha_hora, fold) no coinciden con las de validación ({int(unido['_y'].isna().sum())} faltan)")
    if not np.allclose(unido["_y"], unido["y_true"], equal_nan=True):
        raise ValueError("y_true no coincide con el target de las filas de validación")
    if unido["_pred"].isna().any():
        raise ValueError("pred contiene NaN")
    if (unido["_pred"] < 0).any():
        raise ValueError("pred contiene valores negativos")
    if df["modelo"].nunique() != 1:
        raise ValueError(f"La columna modelo debe tener un único valor y tiene {df['modelo'].nunique()}")


def guardar_oof(df: pd.DataFrame, X, y) -> Path:
    """Valida el OOF y lo escribe en ``reports/oof/<modelo>.csv`` (``fecha_hora`` ISO, sin índice). Devuelve la ruta."""
    validar_oof(df, X, y)
    DIR_OOF.mkdir(parents=True, exist_ok=True)
    ruta = DIR_OOF / f"{df['modelo'].iloc[0]}.csv"
    salida = df[COLUMNAS_OOF].copy()
    salida["fecha_hora"] = pd.to_datetime(salida["fecha_hora"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    salida.to_csv(ruta, index=False)
    return ruta


def cargar_oof(modelo: str) -> pd.DataFrame:
    """Lee ``reports/oof/<modelo>.csv`` con ``fecha_hora`` como datetime."""
    return pd.read_csv(DIR_OOF / f"{modelo}.csv", parse_dates=["fecha_hora"])


def metricas_oof(df: pd.DataFrame) -> pd.DataFrame:
    """Métricas por fold de un OOF, con las columnas de ``METRICAS`` y el formato de ``por_fold`` de ``validar_temporal``."""
    filas = []
    for k, g in df.groupby("fold", sort=True):
        filas.append({"fold": int(k), "n_val": len(g), "val_inicio": g["fecha_hora"].min(), "val_fin": g["fecha_hora"].max(),
                      **calcular_metricas(g["y_true"], g["pred"])})
    return pd.DataFrame(filas)
