"""Pruebas rápidas de ``src/monitoreo.py`` y de la pestaña «Monitoreo» (sin levantar el servidor)."""
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from app.pestanas import monitoreo as pestana
from src import monitoreo


def test_psi_distribuciones_iguales_es_casi_cero():
    rng = np.random.default_rng(0)
    ref = rng.normal(100, 30, 5000)
    cortes = monitoreo.cortes_referencia(ref)
    assert len(cortes) == 9
    assert monitoreo.psi(ref, ref, cortes) == pytest.approx(0, abs=1e-9)
    assert monitoreo.psi(ref, rng.normal(100, 30, 5000), cortes) < 0.05


def test_psi_distribucion_desplazada_supera_umbral():
    rng = np.random.default_rng(1)
    ref = rng.normal(100, 30, 5000)
    cortes = monitoreo.cortes_referencia(ref)
    assert monitoreo.psi(ref, rng.normal(140, 30, 2000), cortes) > 0.25


def test_psi_bins_vacios_usan_epsilon_y_no_dan_infinito():
    ref = np.arange(1000.0)
    cortes = monitoreo.cortes_referencia(ref)
    p = monitoreo.psi(ref, np.full(50, 5000.0), cortes)  # todo cae en el último bin; los otros 9 quedan vacíos
    assert np.isfinite(p) and p > 1
    assert np.isnan(monitoreo.psi(ref, [np.nan], cortes))


def test_metricas_dia_caso_a_mano():
    pred = pd.DataFrame({"prediccion": [10.0, 20.0, 5.0, 100.0], "lags_faltantes": [0, 1, 2, 0]})
    real = np.array([10.0, 30.0, np.nan, 100.0])  # la hora 3 no tiene registro
    m = monitoreo.metricas_dia(pred, real)
    esperado = np.sqrt(np.mean([0.0, (np.log(31) - np.log(21)) ** 2, 0.0]))
    assert m["rmsle"] == pytest.approx(esperado)
    assert m["pct_subestimacion"] == pytest.approx(100 / 3)  # solo 20 < 0.8 * 30 entre las 3 horas con registro
    assert m["total_pred"] == 135.0 and m["total_real"] == 140.0
    assert m["horas_registro"] == 3 and m["lags_faltantes"] == 3


def test_metricas_dia_sin_registro_da_nan():
    m = monitoreo.metricas_dia(pd.DataFrame({"prediccion": [1.0, 2.0], "lags_faltantes": [0, 0]}), [np.nan, np.nan])
    assert np.isnan(m["rmsle"]) and np.isnan(m["pct_subestimacion"]) and m["horas_registro"] == 0


def _diario(rmsle, psi_=None, inicio="2012-07-01"):
    n = len(rmsle)
    psi_ = [0.0] * n if psi_ is None else psi_
    return pd.DataFrame({"fecha": pd.date_range(inicio, periods=n), "rmsle": rmsle, "psi_demanda": psi_, "psi_lag_24": [0.0] * n})


def test_alarmas_detectan_rachas_exactas():
    # 2 días (no basta), 3 días (basta, justo), 1 día aislado, 4 días
    rmsle = [0.1, 0.5, 0.5, 0.1, 0.5, 0.5, 0.5, 0.1, 0.6, 0.1, 0.5, 0.5, 0.5, 0.5]
    ev = monitoreo.alarmas(_diario(rmsle))
    ev = ev[ev["tipo"] == "error_rmsle"].reset_index(drop=True)
    assert len(ev) == 2
    assert ev.loc[0, "inicio"] == pd.Timestamp("2012-07-05") and ev.loc[0, "fin"] == pd.Timestamp("2012-07-07") and ev.loc[0, "dias"] == 3
    assert ev.loc[0, "dia_alarma"] == pd.Timestamp("2012-07-07")
    assert ev.loc[1, "inicio"] == pd.Timestamp("2012-07-11") and ev.loc[1, "dias"] == 4 and ev.loc[1, "dia_alarma"] == pd.Timestamp("2012-07-13")


def test_alarmas_umbral_estricto_y_psi_siete_dias():
    ev = monitoreo.alarmas(_diario([0.475] * 5))                 # igual al umbral no excede
    assert ev.empty and list(ev.columns[:3]) == ["tipo", "inicio", "fin"]
    ev = monitoreo.alarmas(_diario([0.1] * 14, [0.3] * 6 + [0.1] + [0.3] * 7))   # 6 días no alcanzan; 7 sí
    assert ev["tipo"].tolist() == ["psi_demanda"] and ev.loc[0, "dias"] == 7 and ev.loc[0, "inicio"] == pd.Timestamp("2012-07-08")


def test_alarmas_un_dia_sin_dato_corta_la_racha():
    ev = monitoreo.alarmas(_diario([0.5, 0.5, np.nan, 0.5, 0.5]))
    assert ev.empty


def test_alarmas_dia_faltante_en_el_calendario_corta_la_racha():
    d = _diario([0.5] * 5).drop(index=2)   # falta el 3.er día del calendario
    assert monitoreo.alarmas(d).empty


def test_dias_con_alarma_marca_los_periodos():
    d = _diario([0.5, 0.5, 0.5, 0.1])
    marcado = monitoreo.dias_con_alarma(d, monitoreo.alarmas(d))
    assert marcado["alarma_error_rmsle"].tolist() == [True, True, True, False]


# --- pestaña ---

def test_pestana_carga_los_csv_y_produce_figuras():
    datos = pestana.cargar()
    assert len(datos["diario"]) == 184 and {"rmsle", "psi_demanda", "psi_lag_24"} <= set(datos["diario"].columns)
    for texto, regla in pestana.REGLAS.items():
        fig_r, fig_p, resumen, tabla = pestana.vista(texto)
        assert isinstance(fig_r, Figure) and isinstance(fig_p, Figure)
        assert "RMSLE global" in resumen and "Sandy" in resumen
        assert len(tabla) == len(pestana.eventos_regla(datos, regla))
    assert isinstance(pestana.figura_politica(datos["politica_mensual"]), Figure)
    assert len(pestana.tabla_politica(datos["politica_mensual"])) == 7  # jul-dic más la fila global


def test_pestana_cifras_coherentes_con_el_test():
    datos = pestana.cargar()
    g = datos["politica_mensual"].query("mes == 'global'").iloc[0]
    assert g["rmsle_sin"] == pytest.approx(0.3505, abs=5e-4) and g["rmsle_con"] < g["rmsle_sin"]
    assert "RMSLE global del replay:** 0.350" in pestana.texto_resumen(datos, "inicial")


def test_pestana_regla_desconocida_se_rechaza():
    with pytest.raises(ValueError):
        pestana.eventos_regla(pestana.cargar(), "otra")


def test_pestana_falta_un_csv(tmp_path):
    with pytest.raises(FileNotFoundError, match="notebook"):
        pestana.cargar.__wrapped__(tmp_path)
