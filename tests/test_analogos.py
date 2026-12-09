"""Pruebas rápidas de los días análogos (S7-T1). No entrenan nada: usan los vectores exportados por S6-T6."""
import numpy as np
import pandas as pd
import pytest

from config.config import CONFIG
from src import analogos as an
from src.servicio import Predictor, datos_dia


@pytest.fixture(scope="module")
def predictor():
    return an.PredictorAnalogos("calendario", k=7)


@pytest.mark.parametrize("fecha", ["2011-03-02", "2012-05-16", "2012-09-12"])
def test_analogos_solo_anteriores_y_k_vecinos(predictor, fecha):
    d = datos_dia(fecha)
    a = predictor.analogos(fecha, d["pronostico"], d["historial"], d["feriado"])
    assert len(a) == 7
    assert (a["fecha_analogo"] < pd.Timestamp(fecha)).all()
    assert a["fecha_analogo"].is_unique
    assert (a["fecha_analogo"] >= pd.Timestamp(CONFIG["fecha_inicio"]) + pd.Timedelta(days=an.DIAS_INCOMPLETOS)).all()
    assert a["similitud"].is_monotonic_decreasing


def test_salida_24_valores_no_negativos(predictor):
    d = datos_dia("2012-08-15")
    out = predictor.predecir_dia("2012-08-15", d["pronostico"], d["historial"], d["feriado"])
    assert isinstance(predictor, Predictor) and predictor.nombre == "analogos"
    assert len(out) == 24 and out["hr"].tolist() == list(range(24))
    assert {"prediccion", "lags_faltantes", "respaldo"} <= set(out.columns)
    assert np.isfinite(out["prediccion"]).all() and (out["prediccion"] >= 0).all()


def test_solo_usa_el_historial_entregado(predictor):
    """Si el historial termina antes, los candidatos son solo los días de ese historial (sin mirar el futuro)."""
    d = datos_dia("2012-05-16")
    corto = d["historial"][d["historial"].index < pd.Timestamp("2012-03-01")]
    a = predictor.analogos("2012-05-16", d["pronostico"], corto, d["feriado"])
    assert (a["fecha_analogo"] < pd.Timestamp("2012-03-01")).all()
    out = predictor.predecir_dia("2012-05-16", d["pronostico"], corto, d["feriado"])
    assert (out["lags_faltantes"] == 3).all()


def test_rechaza_historial_con_futuro_y_k_invalido(predictor):
    d = datos_dia("2012-05-16")
    con_futuro = pd.concat([d["historial"], pd.Series([1.0], index=[pd.Timestamp("2012-05-16 03:00")])])
    with pytest.raises(ValueError):
        predictor.predecir_dia("2012-05-16", d["pronostico"], con_futuro, False)
    with pytest.raises(ValueError):
        an.PredictorAnalogos("calendario", k=3)


def test_nivel_reciente_usa_ultimo_nivel_conocido():
    idx = pd.date_range("2012-01-01", periods=48, freq="h")
    h = pd.Series(np.r_[np.full(24, 10.0), np.full(24, 30.0)], index=idx)
    assert an.nivel_reciente(h, "2012-01-03") == pytest.approx(20.0)
    assert an.nivel_reciente(h[:24], "2012-01-05") == pytest.approx(10.0)   # historial viejo: último nivel conocido
    assert np.isnan(an.nivel_reciente(h[:0], "2012-01-03"))


def test_tabla_analogos_sin_fuga():
    t = pd.read_csv(CONFIG["dir_reports"] / "app" / "analogos.csv", parse_dates=["fecha", "fecha_analogo"])
    assert (t["fecha_analogo"] < t["fecha"]).all()
    assert t["fecha"].nunique() == 716 and t.groupby("fecha").size().max() == 5
    assert set(t["rango"]) == {1, 2, 3, 4, 5}
    assert not t.duplicated(["fecha", "fecha_analogo"]).any()
    assert t["fecha"].min() >= pd.Timestamp("2011-01-16")
    for _, g in t.groupby("fecha"):
        assert g.sort_values("rango")["similitud"].is_monotonic_decreasing
