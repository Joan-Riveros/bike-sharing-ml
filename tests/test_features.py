"""Pruebas de ``src/features.py``: los lags miran solo el pasado y el preprocesador no deja pasar el target."""
import numpy as np
import pytest

from src.data_loader import load_data, temporal_split, separar_xy
from src.features import agregar_lags, build_preprocessor


@pytest.fixture(scope="module")
def df():
    return load_data()


@pytest.mark.parametrize("h", [24, 168, 336])
def test_lags_solo_miran_el_pasado(df, h):
    col = agregar_lags(df, horas=(24, 168, 336))[f"lag_{h}"]
    assert col.iloc[:h].isna().all()                                     # sin pasado, sin lag
    np.testing.assert_array_equal(col.to_numpy()[h:], df["cnt"].to_numpy()[:-h])  # lag_h en t es cnt en t-h
    # cambiar el último valor (el futuro de todo lo demás) no altera ningún lag anterior
    modificado = df.copy()
    modificado.iloc[-1, modificado.columns.get_loc("cnt")] = 99999.0
    assert agregar_lags(modificado, horas=(h,)).iloc[:-1][f"lag_{h}"].equals(col.iloc[:-1])


def test_agregar_lags_no_modifica_la_entrada(df):
    antes = df.columns.tolist()
    agregar_lags(df)
    assert df.columns.tolist() == antes


def test_agregar_lags_exige_serie_continua(df):
    with pytest.raises(AssertionError):
        agregar_lags(df.drop(df.index[100]))


def test_preprocesador_no_deja_pasar_el_target():
    """Aunque X traiga casual, registered, cnt e instant, ninguna columna de salida los contiene."""
    train, _ = temporal_split(agregar_lags(load_data(), horas=(24, 168, 336)))
    X, _ = separar_xy(train)
    X = X.iloc[:2000].copy()
    for col in ("casual", "registered", "cnt", "instant"):  # se reinyectan a propósito
        X[col] = train.loc[X.index, col]
    Z = build_preprocessor(lags=("lag_24", "lag_168", "lag_336")).fit_transform(X)
    for prohibida in ("casual", "registered", "cnt", "instant", "dteday"):
        assert not any(c == prohibida or c.startswith(prohibida + "_") for c in Z.columns), prohibida
    assert {"lag_24", "lag_168", "lag_336"} <= set(Z.columns)
    assert len(Z) == len(X)
