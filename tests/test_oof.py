"""Pruebas del contrato OOF (plan de la Parte II §3.3). Rápidas: no entrenan ningún modelo."""
import numpy as np
import pandas as pd
import pytest

from config.config import CONFIG
from src.data_loader import load_data, temporal_split, separar_xy
from src.features import agregar_lags
from src.evaluate import COLUMNAS_OOF, DIR_OOF, filas_validacion, validar_oof, cargar_oof, metricas_oof


@pytest.fixture(scope="module")
def train():
    mf = CONFIG["modelo_final"]
    train_l, _ = temporal_split(agregar_lags(load_data(), horas=mf["horas_lags"]))
    X, y = separar_xy(train_l)
    return X, np.asarray(y, float)


@pytest.fixture(scope="module")
def oof_valido(train):
    X, y = train
    df = filas_validacion(X, y)
    df["pred"] = float(np.mean(y))
    df["modelo"] = "media"
    return df[COLUMNAS_OOF]


def test_filas_validacion(train):
    X, y = train
    df = filas_validacion(X, y)
    assert len(X) == 13003 and len(df) == 7300
    assert df["fold"].value_counts().sort_index().tolist() == [1460] * 5
    assert df["fecha_hora"].is_monotonic_increasing and not df["fecha_hora"].duplicated().any()
    assert df["fecha_hora"].max() <= pd.Timestamp(CONFIG["ultima_hora_train"])
    assert not df["y_true"].isna().any()
    for k, g in df.groupby("fold"):  # el train de cada fold termina antes de su validación (gap de 24 filas)
        i_ini = X.index.get_loc(g["fecha_hora"].min())
        assert X.index[i_ini - CONFIG["lgbm"]["gap_con_lags"] - 1] < g["fecha_hora"].min()


def test_acepta_oof_valido(train, oof_valido):
    validar_oof(oof_valido, *train)


@pytest.mark.parametrize("caso", ["falta_columna", "sobra_columna", "fila_menos", "fecha_cambiada", "y_true_distinto",
                                  "pred_nan", "pred_negativa", "dos_modelos"])
def test_rechaza_invalidos(train, oof_valido, caso):
    df = oof_valido.copy()
    if caso == "falta_columna":
        df = df.drop(columns="fold")
    elif caso == "sobra_columna":
        df["extra"] = 1
    elif caso == "fila_menos":
        df = df.iloc[1:]
    elif caso == "fecha_cambiada":
        df.loc[0, "fecha_hora"] = df.loc[0, "fecha_hora"] + pd.Timedelta(days=400)
    elif caso == "y_true_distinto":
        df.loc[5, "y_true"] += 1
    elif caso == "pred_nan":
        df.loc[7, "pred"] = np.nan
    elif caso == "pred_negativa":
        df.loc[7, "pred"] = -1.0
    elif caso == "dos_modelos":
        df.loc[0, "modelo"] = "otro"
    with pytest.raises(ValueError):
        validar_oof(df, *train)


def test_metricas_oof(oof_valido):
    m = metricas_oof(oof_valido)
    assert m["fold"].tolist() == [1, 2, 3, 4, 5] and {"rmsle", "rmse", "mae", "r2"} <= set(m.columns)


def test_oof_lgbm_si_existe(train):
    if not (DIR_OOF / "lgbm.csv").exists():
        pytest.skip("reports/oof/lgbm.csv no existe")
    df = cargar_oof("lgbm")
    validar_oof(df, *train)
    assert len(df) == 7300 and (df["modelo"] == "lgbm").all()
