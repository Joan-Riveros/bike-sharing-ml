"""Pruebas de S6-T7: pestaña «Próxima semana», registro de predictores y error por día de horizonte."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import app as app_modulo
from app.pestanas import semana
from src import servicio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import error_horizonte  # noqa: E402

LUNES = "2012-09-17"


def test_pestana_registrada_y_construye():
    nombres = [n for n, _ in app_modulo.PESTANAS]
    assert nombres.index("Próxima semana") == nombres.index("Reproducir un día real") + 1
    assert app_modulo.demo is not None


def test_semana_de_ejemplo_da_168_horas_y_7_filas():
    r = semana.reproducir_semana(LUNES)
    assert len(r["horas"]) == 168 and len(r["tabla"]) == 7
    assert r["horas"]["prediccion"].notna().all() and (r["horas"]["prediccion"] >= 0).all()
    assert r["tabla"]["RMSLE del día"].notna().all()
    assert r["figura"] is not None and r["figura_error"] is not None


def test_semana_el_dia_1_coincide_con_el_predictor_de_un_dia():
    r = semana.reproducir_semana(LUNES)
    d = servicio.datos_dia(LUNES)
    uno = servicio.cargar_predictor("lgbm", "evaluacion").predecir_dia(LUNES, d["pronostico"], d["historial"], d["feriado"])
    assert np.allclose(r["horas"]["prediccion"].to_numpy()[:24], uno["prediccion"].to_numpy())


@pytest.mark.parametrize("fecha", ["2012-09-18", "2012-06-25", "2012-12-31", "2013-01-07", "no es fecha"])
def test_lunes_invalido_se_rechaza(fecha):
    with pytest.raises(ValueError):
        semana.reproducir_semana(fecha)


def test_opciones_de_lunes_son_lunes_del_test():
    assert semana.OPCIONES_LUNES[0] == "2012-07-02" and semana.OPCIONES_LUNES[-1] == "2012-12-24"
    assert all(pd.Timestamp(d).dayofweek == 0 for d in semana.OPCIONES_LUNES)


def test_error_horizonte_csv():
    e = semana.cargar_error_horizonte()
    assert len(e) == 7 and e["horizonte"].tolist() == list(range(1, 8))
    assert list(e.columns) == error_horizonte.COLUMNAS
    assert (e["rmsle_p10"] <= e["rmsle_media"]).all() and (e["rmsle_media"] <= e["rmsle_p90"]).all()


def test_calculo_del_error_no_toca_el_test():
    """Todas las semanas medidas empiezan y terminan en train (<= 2012-06-30) y caen dentro de la validación de su fold."""
    _, X, _ = error_horizonte.preparar_referencia()
    semanas = error_horizonte.semanas_validacion(X)
    assert len(semanas) >= 30 and {k for k, _ in semanas} == {1, 2, 3, 4, 5}
    for _, lunes in semanas:
        assert lunes.dayofweek == 0 and lunes + pd.Timedelta(days=6) <= error_horizonte.FECHA_LIMITE
    assert X.index.max() < pd.Timestamp("2012-07-01")


def test_resumir_agrega_por_horizonte():
    dias = pd.DataFrame({"horizonte": [1, 1, 2, 2], "rmsle": [0.2, 0.4, 0.3, 0.5], "horas_registro": [24, 24, 24, 5],
                         "total_real": [100.0, 100.0, 100.0, 100.0], "total_pred": [110.0, 80.0, 90.0, 90.0]})
    r = error_horizonte.resumir(dias)
    assert r["horizonte"].tolist() == [1, 2] and r["n_semanas"].tolist() == [2, 1]  # el día con 5 h se descarta
    assert np.isclose(r.loc[0, "rmsle_media"], 0.3) and np.isclose(r.loc[0, "err_total_media"], 0.15) and np.isclose(r.loc[0, "sesgo_total_medio"], -0.05)


def test_registrar_predictor_es_el_punto_de_extension(monkeypatch):
    class Falso(servicio.Predictor):
        nombre = "falso"

        def __init__(self, uso):
            self.uso = uso

    monkeypatch.setattr(servicio, "_FABRICAS", {})
    monkeypatch.setattr(servicio, "_PREDICTORES", {})
    servicio.registrar_predictor("falso", Falso)
    assert "falso" in servicio.predictores_disponibles() and "lgbm" in servicio.predictores_disponibles()
    p = servicio.cargar_predictor("falso", "evaluacion")
    assert isinstance(p, Falso) and servicio.cargar_predictor("falso", "evaluacion") is p
    with pytest.raises(ValueError):
        servicio.registrar_predictor("lgbm", Falso)
    with pytest.raises(ValueError):
        servicio.cargar_predictor("no_existe", "evaluacion")
