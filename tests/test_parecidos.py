"""Pruebas rápidas de ``scripts/generar_tabla_dias.py`` y de la pestaña «Días parecidos» (sin levantar el servidor)."""
import sys
import time
from pathlib import Path

import pandas as pd
import pytest
from matplotlib.figure import Figure

from app.pestanas import parecidos as p

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
import generar_tabla_dias  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return p.cargar()


def test_tabla_731_dias_y_totales_cuadran_con_hour_csv(df):
    raw = pd.read_csv(RAIZ / "data" / "raw" / "hour.csv")
    assert len(df) == 731 and df["fecha"].is_unique
    assert df["total"].sum() == raw["cnt"].sum() and df["casual"].sum() == raw["casual"].sum()
    assert df["registered"].sum() == raw["registered"].sum() and df["horas_registro"].sum() == len(raw)
    assert (df["tipo_dia"] == "feriado").sum() == 21
    # el csv versionado coincide con lo que genera el script
    nueva = generar_tabla_dias.generar()
    assert nueva["total"].tolist() == df["total"].tolist()


def test_curva_suma_total_y_nan_en_horas_sin_registro(df):
    assert (df[p.COLS_HORA].sum(axis=1) == df["total"]).all()
    assert (df[p.COLS_HORA].notna().sum(axis=1) == df["horas_registro"]).all()
    assert df.loc[df["fecha"] == "2012-10-29", "horas_registro"].iloc[0] == 1


def test_filtros_devuelven_solo_dias_que_cumplen(df):
    s = p.filtrar(df, tipo="laboral", estacion="verano", anio="2012", clima="1", temp_min=20, temp_max=30)
    assert len(s) > 0
    assert (s["tipo_dia"] == "laboral").all() and (s["estacion"] == "verano").all() and (s["anio"] == 2012).all()
    assert (s["clima"] == 1).all() and s["temp_media"].between(20, 30).all()
    assert (p.filtrar(df, mes=3)["mes"] == 3).all()
    assert len(p.filtrar(df, tipo=p.TODOS, estacion=None)) == 731
    assert len(p.filtrar(df, tipo="feriado")) == 21
    assert p.filtrar(df, tipo="feriado", mes=7, anio=2012, clima=4).empty


def test_ranking_ordenado(df):
    s = p.filtrar(df, anio=2012)
    mas, menos = p.ranking(s, mas=True), p.ranking(s, mas=False)
    assert len(mas) == len(menos) == 10
    assert mas["total"].is_monotonic_decreasing and menos["total"].is_monotonic_increasing
    assert mas["total"].iloc[0] == s["total"].max() and menos["total"].iloc[0] == s["total"].min()
    assert set(p.tabla_ranking(s, False).columns) >= {"Fecha", "Total", "Aviso"}


def test_cinco_parecidos_excluyen_referencia_y_distancia_no_decreciente(df):
    ref = pd.Timestamp("2012-09-15")
    sim = p.parecidos(df, ref)
    assert len(sim) == 5 and ref not in set(sim["fecha"])
    assert sim["distancia"].is_monotonic_increasing and (sim["distancia"] >= 0).all()
    dentro = p.filtrar(df, tipo="fin de semana", anio=2012)
    sim2 = p.parecidos(dentro, ref)
    assert set(sim2["fecha"]) <= set(dentro["fecha"]) and ref not in set(sim2["fecha"])
    assert p.distancias(df, ref)["distancia"].iloc[0] == pytest.approx(sim["distancia"].iloc[0])


def test_distancia_cero_con_curva_identica(df):
    d = p.distancias(df, "2012-09-15")
    assert d["distancia"].min() > 0 and (d["horas_comunes"] >= p.MIN_HORAS_COMUN).all()


def test_dia_con_pocas_horas_se_marca(df):
    t = p.tabla_ranking(df[df["fecha"] == "2012-10-29"], mas=False)
    assert "1 h" in t["Aviso"].iloc[0]
    av = p.avisos(df, "2012-10-29", p.parecidos(df, "2012-10-29"))
    assert any("solo 1 de 24" in a for a in av)
    assert p.marca(24) == ""


def test_explorar_extremo_a_extremo_y_modo_condiciones(df):
    r = p.explorar(p.MODO_DEMANDA, tipo="laboral", fecha="2012-09-15")
    assert isinstance(r["figura"], Figure) and len(r["diferencias"]) == 6
    assert r["diferencias"]["Rol"].iloc[0] == "Referencia"
    assert {"Δ total", "Δ temp. (°C)", "Δ humedad (pts)", "Δ viento (km/h)", "Clima", "Tipo de día", "% casual"} <= set(r["diferencias"].columns)
    c = p.explorar(p.MODO_CONDICIONES, fecha="2012-09-15")
    assert c["figura"] is None and "próximamente" in c["avisos"][0]
    with pytest.raises(ValueError):
        p.explorar(p.MODO_DEMANDA, fecha="2013-01-01")
    assert p.explorar(p.MODO_DEMANDA, tipo="feriado", mes=2, anio=2011, clima=4, fecha="2012-09-15")["avisos"]


def test_interacciones_rapidas(df):
    t0 = time.perf_counter()
    p.explorar(p.MODO_DEMANDA, tipo="laboral", estacion="otoño", temp_min=5, temp_max=25, fecha="2012-09-15")
    assert time.perf_counter() - t0 < 1.0
