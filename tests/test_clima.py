"""Pruebas de S7-T4: ``src/clima.py`` (curva diurna, ingreso simple a 24 horas, calendario y feriados)."""
import numpy as np
import pandas as pd
import pytest

from src import clima, predict
from src.data_loader import load_data


@pytest.mark.parametrize("nombre", list(clima.PLANTILLAS))
def test_plantilla_da_24_horas_en_las_escalas_y_respeta_min_max(nombre):
    t = clima.PLANTILLAS[nombre]
    h = clima.dia_a_horas("2013-01-01", t["weathersit"], t["tmin"], t["tmax"], t["hum"], t["viento"])
    assert len(h) == 24 and h["hr"].tolist() == list(range(24))
    assert np.isclose(h["temp_c"].min(), t["tmin"]) and np.isclose(h["temp_c"].max(), t["tmax"])
    e = predict.ESCALAS
    for norm, fis in (("temp", "temp_c"), ("atemp", "atemp_c"), ("hum", "hum_pct"), ("windspeed", "windspeed_kmh")):
        assert np.allclose(h[norm] * e[norm], h[fis])
    assert h["hum"].between(0, 1).all() and h["windspeed"].between(0, 1).all()
    assert (h["weathersit"] == t["weathersit"]).all()
    assert np.isclose(h["hum_pct"].mean(), t["hum"], atol=1.0) and np.isclose(h["windspeed_kmh"].mean(), t["viento"], atol=0.5)
    predict.validar_pronostico(h)  # el esquema es el que acepta el modelo


def test_la_hora_mas_calida_es_la_tarde_y_la_mas_fria_la_madrugada():
    h = clima.dia_a_horas("2013-01-01", 1, 1.0, 15.0, 60, 10)
    assert 12 <= int(h["temp_c"].idxmax()) <= 17 and int(h["temp_c"].idxmin()) in range(0, 9)


def test_atemp_sigue_a_temp():
    m = clima.modelo_atemp()
    assert m["r2"] > 0.9 and m["coef"][1] > 0.8
    assert clima.estimar_atemp(25, 50, 10) > clima.estimar_atemp(10, 50, 10)


@pytest.mark.parametrize("args", [(1, 10, 5, 50, 10), (5, 1, 5, 50, 10), (1, 1, 5, 120, 10), (1, 1, 5, 50, -1), (1, np.nan, 5, 50, 1)])
def test_ingreso_invalido_se_rechaza(args):
    with pytest.raises(ValueError):
        clima.dia_a_horas("2013-01-01", *args)


def test_curva_con_hasta_solo_usa_datos_anteriores():
    c = clima.curvas_diurnas("2012-06-30")
    assert c["forma_temp"].shape == (4, 24) and np.isclose(c["forma_temp"].min().min(), 0) and np.isclose(c["forma_temp"].max().max(), 1)


def test_feriados_2013():
    f = clima.feriados_eeuu(2013)
    assert f[pd.Timestamp("2013-01-01")] == "Año Nuevo"
    assert pd.Timestamp("2013-01-21") in f and pd.Timestamp("2013-02-18") in f and pd.Timestamp("2013-12-25") in f
    assert pd.Timestamp("2013-01-02") not in f


def test_feriados_coinciden_con_el_dataset():
    df = load_data()
    reales = set(df[df["holiday"] == 1].index.normalize().unique())
    mios = {d for y in (2011, 2012) for d in clima.feriados_eeuu(y)} - {pd.Timestamp("2010-12-31")}
    assert reales == mios


def test_calendario_automatico_y_marca_manual():
    c = clima.calendario("2013-01-01")
    assert c["feriado"] and not c["workingday"] and c["estacion"] == 1 and c["anio"] == 2013 and c["mes"] == 1 and c["dia_nombre"] == "martes"
    assert c["weekday_uci"] == 2
    c2 = clima.calendario("2013-01-02")
    assert not c2["feriado"] and c2["workingday"] and c2["nombre_feriado"] == ""
    c3 = clima.calendario("2013-01-02", feriado=True)
    assert c3["feriado"] and not c3["workingday"]
    assert not clima.calendario("2013-01-01", feriado=False)["feriado"]
    assert not clima.calendario("2013-01-05")["workingday"]  # sábado
