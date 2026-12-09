"""Pruebas de ``src/data_loader.py``: serie horaria continua, partición temporal y separación de X, y."""
import pandas as pd
import pytest

from config.config import CONFIG
from src.data_loader import load_data, temporal_split, separar_xy


@pytest.fixture(scope="module")
def df():
    return load_data()


def test_load_data_serie_continua(df):
    assert len(df) == 17544
    assert isinstance(df.index, pd.DatetimeIndex) and df.index.name == "fecha_hora"
    assert df.index.is_unique and df.index.is_monotonic_increasing
    assert (df.index.to_series().diff().dropna() == pd.Timedelta("1h")).all()
    assert df.index[0] == pd.Timestamp("2011-01-01 00:00") and df.index[-1] == pd.Timestamp("2012-12-31 23:00")


def test_load_data_horas_ausentes(df):
    assert int(df["cnt"].isna().sum()) == 165
    # el calendario de las horas ausentes se reconstruye (sin NaN)
    assert not df[["season", "yr", "mnth", "holiday", "weekday", "workingday", "hr"]].isna().any().any()


def test_temporal_split_corta_en_julio_2012(df):
    train, test = temporal_split(df)
    assert train.index.max() == pd.Timestamp("2012-06-30 23:00")
    assert test.index.min() == pd.Timestamp("2012-07-01 00:00")
    assert len(train) + len(test) == len(df)
    assert train.index.max() < test.index.min()


def test_separar_xy_excluye_columnas_prohibidas(df):
    train, _ = temporal_split(df)
    X, y = separar_xy(train)
    for col in ("cnt", "casual", "registered", "instant"):
        assert col not in X.columns
    assert len(X) == len(y) == 13003
    assert y.notna().all() and X.index.equals(y.index)
