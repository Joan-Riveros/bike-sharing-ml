"""Pruebas de ``src/predict.py``: validación del pronóstico y del historial (sin cargar ningún modelo)."""
import pandas as pd
import pytest

from src.predict import COLUMNAS_PRONOSTICO, RANGOS, construir_entrada, validar_pronostico


def _pronostico():
    return pd.DataFrame({"hr": range(24), "weathersit": 1, "temp_c": 20.0, "atemp_c": 22.0,
                         "hum_pct": 50.0, "windspeed_kmh": 10.0})


def _historial(hasta="2012-09-11 23:00", horas=400):
    return pd.Series(100.0, index=pd.date_range(end=hasta, periods=horas, freq="h"))


def test_pronostico_valido_se_acepta_y_ordena():
    p = validar_pronostico(_pronostico().sample(frac=1, random_state=0))
    assert p["hr"].tolist() == list(range(24))
    assert list(p.columns) == COLUMNAS_PRONOSTICO


@pytest.mark.parametrize("col", COLUMNAS_PRONOSTICO)
def test_rechaza_columnas_faltantes(col):
    with pytest.raises(ValueError, match="faltan columnas"):
        validar_pronostico(_pronostico().drop(columns=[col]))


@pytest.mark.parametrize("filas", [23, 25])
def test_rechaza_filas_distintas_de_24(filas):
    p = _pronostico().iloc[:filas] if filas < 24 else pd.concat([_pronostico(), _pronostico().iloc[:1]])
    with pytest.raises(ValueError, match="una fila por cada hora"):
        validar_pronostico(p)


def test_rechaza_horas_repetidas():
    p = _pronostico()
    p.loc[5, "hr"] = 4
    with pytest.raises(ValueError, match="una fila por cada hora"):
        validar_pronostico(p)


def test_rechaza_nan():
    p = _pronostico()
    p.loc[3, "temp_c"] = float("nan")
    with pytest.raises(ValueError, match="vacíos"):
        validar_pronostico(p)


@pytest.mark.parametrize("valor", [0, 5, -1])
def test_rechaza_weathersit_fuera_de_1_a_4(valor):
    p = _pronostico()
    p.loc[0, "weathersit"] = valor
    with pytest.raises(ValueError, match="weathersit"):
        validar_pronostico(p)


@pytest.mark.parametrize("col", list(RANGOS))
@pytest.mark.parametrize("lado", [0, 1])
def test_rechaza_valores_fuera_de_rango(col, lado):
    p = _pronostico()
    lo, hi = RANGOS[col]
    p.loc[7, col] = (lo - 1.0, hi + 1.0)[lado]
    with pytest.raises(ValueError, match="fuera del rango"):
        validar_pronostico(p)


def test_rechaza_entrada_que_no_es_dataframe():
    with pytest.raises(ValueError):
        validar_pronostico([1, 2, 3])


def test_construir_entrada_valida_devuelve_24_filas_con_lags():
    X = construir_entrada("2012-09-12", _pronostico(), _historial())
    assert len(X) == 24 and {"lag_24", "lag_168", "lag_336"} <= set(X.columns)
    assert X["lag_24"].notna().all()


@pytest.mark.parametrize("ultima_hora", ["2012-09-12 00:00", "2012-09-12 10:00", "2012-09-13 00:00"])
def test_construir_entrada_rechaza_historial_del_futuro(ultima_hora):
    with pytest.raises(ValueError, match="futuro"):
        construir_entrada("2012-09-12", _pronostico(), _historial(hasta=ultima_hora))


def test_construir_entrada_rechaza_historial_sin_indice_temporal():
    with pytest.raises(ValueError, match="DatetimeIndex"):
        construir_entrada("2012-09-12", _pronostico(), pd.Series([1.0, 2.0]))
