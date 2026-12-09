"""Prueba LENTA: reproduce el RMSLE de test de la Parte I (0.3505) usando solo la fachada ``src/servicio.py``."""
import numpy as np
import pandas as pd
import pytest

from src import servicio
from src.evaluate import rmsle
from src.servicio import cargar_predictor, datos_dia

RUTA_REFERENCIA = servicio.CONFIG["dir_reports"] / "joan" / "test_predicciones.csv"


@pytest.mark.slow
def test_reproduce_rmsle_0_3505_en_el_test():
    if not servicio.RUTAS_MODELO["evaluacion"].exists():
        pytest.skip("falta models/lgbm_final.joblib: ejecute scripts/entrenar_evaluacion.py")
    ref = pd.read_csv(RUTA_REFERENCIA, parse_dates=["fecha_hora"], index_col="fecha_hora")
    pred = cargar_predictor("lgbm", "evaluacion")
    partes = []
    for dia in pd.date_range("2012-07-01", "2012-12-31", freq="D"):
        d = datos_dia(dia)
        out = pred.predecir_dia(dia, d["pronostico"], d["historial"], d["feriado"])
        partes.append(pd.DataFrame({"y": d["real"].to_numpy(), "pred": out["prediccion"].to_numpy()}, index=out.index))
    res = pd.concat(partes).dropna(subset=["y"])     # las horas ausentes no tienen target
    assert len(res) == len(ref) == 4376
    assert abs(rmsle(res["y"], res["pred"]) - 0.3505) < 5e-4
    assert np.abs(res["pred"].to_numpy() - ref["pred"].reindex(res.index).to_numpy()).max() < 1e-6
    assert np.array_equal(res["y"].to_numpy(), ref["y"].reindex(res.index).to_numpy())
