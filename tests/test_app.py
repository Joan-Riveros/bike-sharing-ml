"""Pruebas de las funciones puras de la app (sin levantar el servidor)."""
import numpy as np
import pandas as pd
import pytest

from app import comun
from app.pestanas import escenario, reproducir
from src import servicio

DIA = "2012-09-19"


def test_reproducir_coincide_con_servicio():
    r = reproducir.reproducir_dia(DIA)
    d = servicio.datos_dia(DIA)
    out = servicio.cargar_predictor("lgbm", "evaluacion").predecir_dia(DIA, d["pronostico"], d["historial"], d["feriado"])
    m = r["metricas"]
    assert np.isclose(m["total_predicho"], out["prediccion"].sum())
    assert np.isclose(m["total_real"], d["real"].sum())
    esperado = np.sqrt(np.mean((np.log1p(d["real"].to_numpy()) - np.log1p(out["prediccion"].to_numpy())) ** 2))
    assert np.isclose(m["rmsle"], esperado) and len(r["tabla"]) == 24


def test_reproducir_avisa_horas_sin_registro():
    r = reproducir.reproducir_dia("2012-10-29")  # Sandy: casi todo el día falta en el dataset
    assert r["metricas"]["horas_con_registro"] < 24 and any("registro" in a for a in r["avisos"])


@pytest.mark.parametrize("fecha", ["2012-06-30", "2013-01-01", "2011-05-05", "no es fecha"])
def test_fecha_fuera_del_test_se_rechaza(fecha):
    with pytest.raises(ValueError):
        reproducir.reproducir_dia(fecha)
    with pytest.raises(ValueError):
        escenario.simular(fecha)


def test_escenario_sin_cambios_da_la_misma_curva():
    s = escenario.simular(DIA, (0, 0, 0, 0), 0, 0, 0)
    assert np.allclose(s["original"], s["modificada"]) and s["delta_total"] == 0 and s["avisos"] == []


def test_tormenta_baja_el_total():
    t = escenario.PLANTILLAS["Tormenta"]
    s = escenario.simular(DIA, t[0], t[1], t[2], t[3])
    assert s["delta_total"] < 0 and s["modificada"].sum() < s["original"].sum()


def test_recortes_de_rango_avisan():
    p = servicio.datos_dia(DIA)["pronostico"]
    nuevo, recortes = escenario.aplicar_cambios(p, (0, 0, 0, 0), d_temp=30, d_hum=80, d_viento=100)
    assert nuevo["temp_c"].max() <= 41 and nuevo["atemp_c"].max() <= 50 and nuevo["hum_pct"].max() <= 100 and nuevo["windspeed_kmh"].max() <= 57
    assert len(recortes) == 4 and all("fuera del rango de entrenamiento" in r for r in recortes)
    _, sin = escenario.aplicar_cambios(p, (0, 0, 0, 0), d_temp=0.5)
    assert sin == []
    assert not pd.Series(nuevo["weathersit"]).equals(pd.Series([0] * 24))


def test_bloque_invalido_se_rechaza():
    with pytest.raises(ValueError):
        escenario.aplicar_cambios(servicio.datos_dia(DIA)["pronostico"], (0, 7, 0, 0))


def test_ejemplos_son_del_test():
    for fecha in comun.EJEMPLOS.values():
        comun.validar_fecha_test(fecha)
    assert comun.miles(1234567.4) == "1 234 567"
