"""Pruebas de S7-T4: pestaña «Simulador: después del dataset» y su banda de error por horizonte."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import app as app_modulo
from app.pestanas import simulador
from config.config import CONFIG
from src.evaluate import get_cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import error_horizonte  # noqa: E402


def test_pestana_registrada_despues_de_proxima_semana_y_construye():
    nombres = [n for n, _ in app_modulo.PESTANAS]
    assert nombres.index("Simulador: después del dataset") == nombres.index("Próxima semana") + 1
    assert app_modulo.demo is not None


def test_avisos_visibles():
    assert "Estamos simulando que hoy es 31/12/2012 para tener datos en los cuales basarnos." in simulador.AVISO_FECHA
    assert "fiestas de fin de año" in simulador.texto_fiestas()


@pytest.mark.parametrize("n", [1, 7])
def test_horas_predichas_no_negativas(n):
    r = simulador.simular(simulador.leer_entradas(simulador.tabla_entrada(n)))
    assert len(r["horas"]) == 24 * n and len(r["tabla"]) == n
    assert r["horas"]["prediccion"].notna().all() and (r["horas"]["prediccion"] >= 0).all()
    assert (r["horas"]["bajo"] <= r["horas"]["prediccion"]).all() and (r["horas"]["prediccion"] <= r["horas"]["alto"]).all()
    assert r["horas"].index[0] == pd.Timestamp("2013-01-01") and r["figura"] is not None


def test_lluvia_baja_la_demanda_frente_al_sol():
    sol = simulador.simular(simulador.leer_entradas(simulador.tabla_entrada(1, "Día soleado de invierno")))["tabla"]["Total predicho"].iloc[0]
    lluvia = simulador.simular(simulador.leer_entradas(simulador.tabla_entrada(1, "Día lluvioso")))["tabla"]["Total predicho"].iloc[0]
    assert lluvia < sol


def test_feriado_y_comparacion_con_2012():
    r = simulador.simular(simulador.leer_entradas(simulador.tabla_entrada(2)))
    assert r["tabla"]["Feriado"].iloc[0] == "Año Nuevo" and r["tabla"]["Feriado"].iloc[1] == "no"
    assert simulador.fecha_equivalente_2012("2013-01-01") == pd.Timestamp("2012-01-03")
    assert pd.Timestamp("2012-01-03").dayofweek == pd.Timestamp("2013-01-01").dayofweek
    assert (r["tabla"]["Total real 2012"] > 0).all()


def test_marcar_feriado_cambia_un_dia_laboral():
    t = simulador.tabla_entrada(2, "Día templado")
    normal = simulador.simular(simulador.leer_entradas(t))["tabla"]["Total predicho"].iloc[1]
    t.iloc[1, 6] = True
    marcado = simulador.simular(simulador.leer_entradas(t))["tabla"]
    assert marcado["Feriado"].iloc[1] != "no" and marcado["Total predicho"].iloc[1] != normal


def test_modo_avanzado_reemplaza_el_dia():
    e = simulador.leer_entradas(simulador.tabla_entrada(1, "Día templado"))
    horas = simulador.tabla_horas_desde(e[0], "2013-01-01")
    base = simulador.simular(e)["tabla"]["Total predicho"].iloc[0]
    assert np.isclose(simulador.simular(e, horas, 1)["tabla"]["Total predicho"].iloc[0], base, rtol=0.02)
    horas.iloc[:, 1] = 3
    assert simulador.simular(e, horas, 1)["tabla"]["Total predicho"].iloc[0] < base
    with pytest.raises(ValueError):
        simulador.simular(e, horas, 2)
    horas.iloc[0, 2] = 500
    with pytest.raises(ValueError):
        simulador.simular(e, horas, 1)


def test_cambiar_horizonte_ajusta_la_tabla():
    t, _ = simulador._cambiar_horizonte(7, simulador.tabla_entrada(1, "Día lluvioso"))
    assert len(t) == 7 and (t.iloc[:, 1] == 3).all()
    t1, _ = simulador._cambiar_horizonte(1, t)
    assert len(t1) == 1


@pytest.mark.parametrize("mod", [("Condición (1-4)", 9), ("Temp. mín (°C)", 30), ("Humedad (%)", 150), ("Viento (km/h)", None)])
def test_entradas_invalidas_se_rechazan(mod):
    t = simulador.tabla_entrada(1)
    t[mod[0]] = t[mod[0]].astype(float)
    t.loc[0, mod[0]] = mod[1] if mod[1] is not None else np.nan
    with pytest.raises(ValueError):
        simulador.leer_entradas(t)


def test_error_horizonte_todos_csv():
    e = simulador.cargar_error_todos()
    assert len(e) == 7 and e["horizonte"].tolist() == list(range(1, 8)) and list(e.columns) == error_horizonte.COLUMNAS_TODOS
    assert (e["err_firmado_p10"] < 0).all() and (e["err_firmado_p90"] > 0).all()           # S8-T4: banda asimétrica, el modelo se queda corto
    assert (e["err_firmado_p90"] > -e["err_firmado_p10"]).all()
    assert (e["rmsle_p10"] <= e["rmsle_media"]).all() and (e["rmsle_media"] <= e["rmsle_p90"]).all()
    assert (e["err_total_media"] > 0).all()
    assert (e["n_semanas"] > 38).all()  # más ventanas que las 38 de solo lunes


def test_ventanas_de_todos_los_dias_no_tocan_el_test():
    _, X, _ = error_horizonte.preparar_referencia()
    inicios = []
    for _, i_va in get_cv(gap=CONFIG["lgbm"]["gap_con_lags"]).split(X):
        inicios += error_horizonte.inicios_de_validacion(X.index[i_va[0]], X.index[i_va[-1]])
    assert len({d.dayofweek for d in inicios}) == 7 and len(inicios) > 200
    assert all(d + pd.Timedelta(days=6) <= error_horizonte.FECHA_LIMITE for d in inicios)
    assert X.index.max() < pd.Timestamp("2012-07-01")


def test_resumir_firmado_calcula_percentiles_de_real_sobre_predicho():
    dias = pd.DataFrame({"horizonte": 1, "rmsle": 0.3, "horas_registro": 24, "total_real": np.arange(1, 101) * 10.0, "total_pred": 100.0})
    r = error_horizonte.resumir(dias, firmado=True)
    esperado = pd.Series(np.arange(1, 101) * 10.0 / 100.0 - 1)
    assert np.isclose(r["err_firmado_p10"].iloc[0], esperado.quantile(0.1)) and np.isclose(r["err_firmado_p90"].iloc[0], esperado.quantile(0.9))
    assert list(error_horizonte.resumir(dias).columns) == error_horizonte.COLUMNAS  # sin firmado el esquema no cambia


def test_banda_asimetrica_sintetica():
    err = pd.DataFrame({"err_firmado_p10": [-0.05, -0.1], "err_firmado_p90": [0.4, 0.5]}, index=pd.Index([1, 2], name="horizonte"))
    pred = pd.Series([100.0, 200.0, 50.0])
    bajo, alto = simulador.banda(pred, pd.Series([1, 2, 1]), err)
    assert np.allclose(bajo, [95.0, 180.0, 47.5]) and np.allclose(alto, [140.0, 300.0, 70.0])
    assert ((bajo < pred) & (pred < alto)).all() and ((alto - pred) > (pred - bajo)).all()


@pytest.mark.parametrize("n", [1, 7])
def test_banda_del_simulador_es_asimetrica_hacia_arriba(n):
    h = simulador.simular(simulador.leer_entradas(simulador.tabla_entrada(n)))["horas"]
    h = h[h["prediccion"] > 0]
    assert (h["bajo"] < h["prediccion"]).all() and (h["prediccion"] < h["alto"]).all()
    assert ((h["alto"] - h["prediccion"]) > (h["prediccion"] - h["bajo"])).all()  # sesgo negativo: sube más de lo que baja
