"""Pruebas de ``src/servicio.py`` con el modelo de evaluación (si no existe, se omiten). Rápidas: solo predicen."""
import joblib
import numpy as np
import pandas as pd
import pytest

from src import predict, servicio
from src.servicio import cargar_predictor, datos_dia, pronosticar_semana

DIA = "2012-09-12"


@pytest.fixture(scope="module")
def pred():
    if not servicio.RUTAS_MODELO["evaluacion"].exists():
        pytest.skip("falta models/lgbm_final.joblib: ejecute scripts/entrenar_evaluacion.py "
                    "(o notebooks/07_evaluacion_final_test.ipynb)")
    return cargar_predictor("lgbm", "evaluacion")


@pytest.fixture(scope="module")
def dia():
    return datos_dia(DIA)


# --- cargar_predictor ---

def test_cargar_predictor_nombre_invalido():
    with pytest.raises(ValueError, match="desconocido"):
        cargar_predictor("no_existe", "evaluacion")


def test_cargar_predictor_uso_invalido():
    with pytest.raises(ValueError, match="Uso desconocido"):
        cargar_predictor("lgbm", "otro")


def test_cargar_predictor_usa_cache(pred):
    assert cargar_predictor("lgbm", "evaluacion") is pred
    assert pred.nombre == "lgbm" and pred.uso == "evaluacion"


# --- datos_dia ---

@pytest.mark.parametrize("fecha", ["2010-12-31", "2013-01-01"])
def test_datos_dia_fuera_de_rango(fecha):
    with pytest.raises(ValueError, match="fuera del dataset"):
        datos_dia(fecha)


def test_datos_dia_pronostico_valido(dia):
    pron = dia["pronostico"]
    assert len(pron) == 24 and pron["hr"].tolist() == list(range(24))
    assert not pron.isna().any().any()
    assert len(predict.validar_pronostico(pron[predict.COLUMNAS_PRONOSTICO])) == 24
    assert isinstance(dia["feriado"], bool)


def test_datos_dia_historial_estrictamente_anterior(dia):
    assert dia["historial"].index.max() == pd.Timestamp(DIA) - pd.Timedelta(hours=1)
    assert dia["historial"].index.min() == pd.Timestamp("2011-01-01")


def test_datos_dia_real_con_nan_solo_en_horas_ausentes():
    """Un día con horas ausentes: el real queda NaN y el clima se marca como imputado solo en esas horas."""
    cnt = servicio._datos()["cnt"]
    fecha = cnt[cnt.isna()].index[0].normalize()
    d = datos_dia(fecha)
    assert d["real"].isna().any()
    np.testing.assert_array_equal(d["pronostico"]["clima_imputado"].to_numpy(), d["real"].isna().to_numpy())
    assert not d["pronostico"][predict.COLUMNAS_PRONOSTICO].isna().any().any()


def test_datos_dia_sin_horas_ausentes_no_marca_imputacion(dia):
    assert not dia["real"].isna().any()
    assert not dia["pronostico"]["clima_imputado"].any()


# --- predecir_dia ---

def test_predecir_dia_formato(pred, dia):
    out = pred.predecir_dia(DIA, dia["pronostico"], dia["historial"], dia["feriado"])
    assert len(out) == 24
    assert {"hr", "prediccion", "lags_faltantes", "respaldo"} <= set(out.columns)
    assert out["hr"].tolist() == list(range(24))
    assert (out["prediccion"] >= 0).all() and out["prediccion"].notna().all()
    assert (out["lags_faltantes"] == 0).all()
    assert (out["respaldo"] == False).all()  # noqa: E712


def test_predecir_dia_rechaza_historial_del_futuro(pred, dia):
    futuro = servicio._datos()["cnt"].loc[: pd.Timestamp(DIA) + pd.Timedelta(hours=5)]
    with pytest.raises(ValueError, match="futuro"):
        pred.predecir_dia(DIA, dia["pronostico"], futuro, dia["feriado"])


# --- pronosticar_semana ---

class _Registro:
    """Predictor de prueba: devuelve una constante y guarda el historial que recibe cada día."""
    def __init__(self):
        self.historiales = []

    def predecir_dia(self, fecha, pronostico, historial_cnt, feriado):
        self.historiales.append(historial_cnt)
        idx = pd.date_range(pd.Timestamp(fecha).normalize(), periods=24, freq="h", name="fecha_hora")
        return pd.DataFrame({"hr": range(24), "prediccion": 100.0 + len(self.historiales)}, index=idx)


def _semana(n, inicio=DIA):
    ds = [datos_dia(pd.Timestamp(inicio) + pd.Timedelta(days=k)) for k in range(n)]
    return [d["pronostico"] for d in ds], [d["feriado"] for d in ds], ds[0]["historial"]


def test_semana_dia_1_igual_a_predecir_dia(pred, dia):
    pronos, feriados, hist = _semana(3)
    sem = pronosticar_semana(pred, DIA, pronos, hist, feriados)
    uno = pred.predecir_dia(DIA, dia["pronostico"], dia["historial"], dia["feriado"])
    d1 = sem[sem["dia_horizonte"] == 1].drop(columns="dia_horizonte")
    pd.testing.assert_frame_equal(d1, uno)
    assert sorted(sem["dia_horizonte"].unique()) == [1, 2, 3] and len(sem) == 72


def test_semana_lag_24_del_dia_2_viene_de_la_prediccion_del_dia_1():
    pronos, feriados, hist = _semana(2)
    reg = _Registro()
    sem = pronosticar_semana(reg, DIA, pronos, hist, feriados)
    hist2 = reg.historiales[1]
    dia2 = pd.Timestamp(DIA) + pd.Timedelta(days=1)
    X2 = predict.construir_entrada(dia2, pronos[1], hist2, feriados[1])
    pred_d1 = sem[sem["dia_horizonte"] == 1]["prediccion"].to_numpy()
    np.testing.assert_array_equal(X2["lag_24"].to_numpy(), pred_d1)
    # el lag_168 sigue saliendo del dato real
    np.testing.assert_array_equal(X2["lag_168"].to_numpy(), hist.reindex(X2.index - pd.Timedelta(hours=168)).to_numpy())


@pytest.mark.parametrize("n", [0, 8])
def test_semana_rechaza_0_u_8_dias(n):
    pronos, feriados, hist = _semana(1)
    with pytest.raises(ValueError, match="1 a 7"):
        pronosticar_semana(_Registro(), DIA, pronos * n, hist, feriados * n)


def test_semana_rechaza_feriados_de_otra_longitud():
    pronos, feriados, hist = _semana(2)
    with pytest.raises(ValueError, match="feriado"):
        pronosticar_semana(_Registro(), DIA, pronos, hist, feriados[:1])


# --- modelo de producción ---

def test_produccion_distinto_del_de_evaluacion_y_advierte_yr(pred, dia):
    ruta = servicio.RUTAS_MODELO["produccion"]
    if not ruta.exists():
        pytest.skip("falta models/prod/lgbm.joblib: ejecute scripts/entrenar_produccion.py")
    prod = cargar_predictor("lgbm", "produccion")
    assert prod.uso == "produccion" and prod is not pred
    ent_prod, ent_eval = prod.paquete["entrenado_con"], pred.paquete["entrenado_con"]
    assert ent_prod != ent_eval and ent_prod["hasta"] > ent_eval["hasta"] and ent_prod["filas"] > ent_eval["filas"]
    # 2013 queda fuera de lo visto en el entrenamiento: yr se fija en 1 y se avisa
    pron = dia["pronostico"][predict.COLUMNAS_PRONOSTICO]
    with pytest.warns(UserWarning, match="yr = 1"):
        out = prod.predecir_dia("2013-01-05", pron, servicio.ultimo_historial(14), False)
    assert len(out) == 24 and (out["prediccion"] >= 0).all()
