"""Pruebas de los predictores de S6-T7b (``src/predictores.py``): ensamble, respaldo sin lags y carga perezosa.

Usan solo días de validación (antes de 2012-07-01); no evalúan nada sobre el test. Lo que depende de modelos entrenados
(``scripts/entrenar_componentes.py``) se omite si faltan.
"""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src import ensamble, predictores, servicio
from src.servicio import cargar_predictor, datos_dia, pronosticar_semana

DIA = "2012-03-15"          # validación (fold 4)
LUNES = "2012-03-12"        # validación: semana completa antes de 2012-07-01


def _necesita(nombre: str, uso: str = "evaluacion"):
    if nombre not in servicio.predictores_disponibles(uso) and nombre != "lgbm_sin_lags":
        pytest.skip(f"{nombre} no disponible: {servicio.motivos_no_disponibles(uso).get(nombre, '')}")
    if nombre == "lgbm_sin_lags" and not predictores._ruta_ok("lgbm_sin_lags", uso)[0]:
        pytest.skip("falta lgbm_sin_lags: ejecute scripts/entrenar_componentes.py")


# --- ensamble ---

class _Fijo(servicio.PredictorConRespaldo):
    """Componente de prueba: devuelve una predicción constante."""
    def __init__(self, valor):
        self.valor, self.uso = valor, "evaluacion"

    def _base(self, fecha, pronostico, historial_cnt, feriado=False):
        idx = pd.date_range(pd.Timestamp(fecha).normalize(), periods=24, freq="h", name="fecha_hora")
        return pd.DataFrame({"hr": range(24), "prediccion": float(self.valor), "lags_faltantes": 0}, index=idx)


def test_ensamble_es_expm1_del_promedio_de_log1p_con_componentes_de_prueba():
    d = datos_dia(DIA)
    ens = predictores.PredictorEnsamble({"a": _Fijo(10.0), "b": _Fijo(100.0), "c": _Fijo(400.0)}, "evaluacion")
    out = ens.predecir_dia(DIA, d["pronostico"], d["historial"], d["feriado"])
    esperado = np.expm1(np.mean(np.log1p([10.0, 100.0, 400.0])))
    assert np.allclose(out["prediccion"], esperado) and (out["respaldo"] == False).all()  # noqa: E712
    assert np.allclose(ens.pesos, 1 / 3) and ensamble.combinar_log(np.log1p([[10.0, 100.0, 400.0]]), ens.pesos)[0] == pytest.approx(esperado)


def test_ensamble_real_es_el_promedio_en_log_de_sus_componentes():
    _necesita("ensamble")
    d = datos_dia(DIA)
    args = (DIA, d["pronostico"], d["historial"], d["feriado"])
    ens = cargar_predictor("ensamble", "evaluacion")
    assert list(ens.componentes) == ["lgbm_semillas", "chronos2", "tcn"]
    out = ens.predecir_dia(*args)
    comp = [cargar_predictor(n, "evaluacion").predecir_dia(*args)["prediccion"].to_numpy() for n in predictores.COMPONENTES_ENSAMBLE]
    esperado = np.expm1(np.mean([np.log1p(c) for c in comp], axis=0))
    np.testing.assert_allclose(out["prediccion"].to_numpy(), esperado, rtol=1e-6)
    assert len(out) == 24 and (out["prediccion"] >= 0).all() and not out["respaldo"].any()


def test_semana_encadenada_con_el_ensamble_en_validacion():
    _necesita("ensamble")
    ds = [datos_dia(pd.Timestamp(LUNES) + pd.Timedelta(days=k)) for k in range(7)]
    out = pronosticar_semana(cargar_predictor("ensamble", "evaluacion"), LUNES, [d["pronostico"] for d in ds], ds[0]["historial"],
                             [d["feriado"] for d in ds])
    assert len(out) == 168 and sorted(out["dia_horizonte"].unique()) == list(range(1, 8))
    assert out["prediccion"].notna().all() and (out["prediccion"] >= 0).all()


@pytest.mark.parametrize("nombre", ["lgbm_semillas", "tcn", "gru", "chronos2"])
def test_cada_predictor_cumple_el_contrato(nombre):
    _necesita(nombre)
    d = datos_dia(DIA)
    out = cargar_predictor(nombre, "evaluacion").predecir_dia(DIA, d["pronostico"], d["historial"], d["feriado"])
    assert len(out) == 24 and out["hr"].tolist() == list(range(24))
    assert {"hr", "prediccion", "lags_faltantes", "respaldo"} <= set(out.columns)
    assert (out["prediccion"] >= 0).all() and out["prediccion"].notna().all() and (out["lags_faltantes"] == 0).all()


# --- respaldo cuando faltan todos los lags ---

def _vacio():
    return pd.Series([], index=pd.DatetimeIndex([]), dtype=float, name="cnt")


@pytest.mark.parametrize("nombre", ["lgbm", "lgbm_semillas"])
def test_respaldo_con_historial_vacio(nombre):
    _necesita("lgbm_sin_lags")
    _necesita(nombre) if nombre != "lgbm" else None
    d = datos_dia(DIA)
    out = cargar_predictor(nombre, "evaluacion").predecir_dia(DIA, d["pronostico"], _vacio(), d["feriado"])
    assert out["respaldo"].all() and (out["lags_faltantes"] == 3).all()
    sin = cargar_predictor("lgbm_sin_lags", "evaluacion").predecir_dia(DIA, d["pronostico"], d["historial"], d["feriado"])
    np.testing.assert_allclose(out["prediccion"].to_numpy(), sin["prediccion"].to_numpy())
    con_lags = cargar_predictor(nombre, "evaluacion").predecir_dia(DIA, d["pronostico"], d["historial"], d["feriado"])
    assert not con_lags["respaldo"].any()
    assert out["prediccion"].sum() > 0.5 * con_lags["prediccion"].sum()          # sin respaldo el modelo con lags quedaba muy por debajo


def test_respaldo_no_emite_el_aviso_de_horas_sin_lags(recwarn):
    _necesita("lgbm_sin_lags")
    d = datos_dia(DIA)
    cargar_predictor("lgbm", "evaluacion").predecir_dia(DIA, d["pronostico"], _vacio(), d["feriado"])
    assert not [w for w in recwarn.list if "sin ningún lag" in str(w.message)]


def test_respaldo_solo_en_las_horas_sin_ningun_lag():
    """Si se quita del historial lo que cubre las 3 lags de una hora, solo esa hora cae al respaldo."""
    _necesita("lgbm_sin_lags")
    d = datos_dia(DIA)
    hist = d["historial"].copy()
    dia = pd.Timestamp(DIA)
    h = 10
    hist = hist.drop([dia + pd.Timedelta(hours=h - 24), dia + pd.Timedelta(hours=h) - pd.Timedelta(hours=168),
                      dia + pd.Timedelta(hours=h) - pd.Timedelta(hours=336)])
    out = cargar_predictor("lgbm", "evaluacion").predecir_dia(DIA, d["pronostico"], hist, d["feriado"])
    assert out["respaldo"].sum() == 1 and out.loc[out["hr"] == h, "respaldo"].item()
    assert out.loc[out["hr"] == h, "lags_faltantes"].item() == 3


def test_sin_lags_en_produccion_existe_si_se_entreno():
    if not predictores._ruta_ok("lgbm_sin_lags", "produccion")[0]:
        pytest.skip("falta models/prod/lgbm_sin_lags.joblib")
    assert "lgbm_sin_lags" not in servicio.predictores_disponibles("produccion")   # oculto de las listas
    p = cargar_predictor("lgbm_sin_lags", "produccion")
    d = datos_dia("2012-12-20")
    assert p.uso == "produccion" and len(p.predecir_dia("2012-12-20", d["pronostico"], d["historial"], d["feriado"])) == 24


# --- carga perezosa y pesos ausentes ---

def test_importar_servicio_no_importa_torch_ni_chronos():
    codigo = "import sys; import src.servicio; assert 'torch' not in sys.modules and 'chronos' not in sys.modules, 'se importó torch o chronos'"
    r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_sin_pesos_los_predictores_no_se_ofrecen_y_dicen_por_que(monkeypatch):
    ausente = predictores.DIR / "no_existe"
    monkeypatch.setattr(predictores, "RUTAS", {n: {u: ausente / f"{n}_{u}" for u in r} for n, r in predictores.RUTAS.items()})
    disp = servicio.predictores_disponibles("evaluacion")
    for n in ("lgbm_semillas", "tcn", "gru", "ensamble"):
        assert n not in disp
    assert "lgbm" in disp
    motivos = servicio.motivos_no_disponibles("evaluacion")
    assert {"lgbm_semillas", "tcn", "gru", "ensamble"} <= set(motivos) and all(motivos[n] for n in motivos)
    with pytest.raises(FileNotFoundError, match="no está disponible"):
        cargar_predictor("tcn", "evaluacion")
    assert servicio._predictor_respaldo("evaluacion") is None


def test_sin_torch_ni_chronos_no_se_ofrecen_las_redes(monkeypatch):
    monkeypatch.setattr(predictores, "find_spec", lambda nombre: None)
    disp = servicio.predictores_disponibles("evaluacion")
    assert not {"gru", "tcn", "chronos2", "ensamble"} & set(disp)
    assert "librería" in servicio.motivos_no_disponibles("evaluacion")["tcn"]


def test_la_app_se_construye_sin_los_pesos_de_torch(monkeypatch):
    ausente = predictores.DIR / "no_existe"
    monkeypatch.setattr(predictores, "RUTAS", {n: {u: ausente / f"{n}_{u}" for u in r} for n, r in predictores.RUTAS.items()})
    monkeypatch.setattr(predictores, "find_spec", lambda nombre: None)
    from app import app as app_principal
    from app.pestanas import reproducir, semana
    assert reproducir.extras_disponibles() == []
    assert "no disponible" in reproducir.texto_no_disponibles()
    demo = app_principal.construir_demo()
    assert demo is not None
    r = reproducir.reproducir_dia("2012-09-19", ["GRU", "Ensamble"])                 # no falla: avisa y deja solo LightGBM
    assert len(r["comparacion"]) == 1 and sum("no está disponible" in a for a in r["avisos"]) == 2
    assert semana.servicio.predictores_disponibles() == ["lgbm"]


# --- entradas de las redes ---

def test_tensores_dia_coinciden_con_el_escalador_del_entrenamiento():
    _necesita("gru")
    from src.dl import datos as dd, inferencia
    redes = inferencia.cargar_gru_redes()
    d = datos_dia(DIA)
    t = inferencia.tensores_dia(redes.escalador, DIA, d["pronostico"], d["historial"], d["feriado"])
    ref = redes.escalador.transform(pd.DatetimeIndex([DIA]))
    for k in ("hist", "fut_num", "fut_cat"):
        np.testing.assert_allclose(t[k].numpy(), ref[k].numpy(), atol=1e-5, err_msg=k)


def test_redes_rechazan_historial_del_futuro():
    _necesita("tcn")
    d = datos_dia(DIA)
    futuro = servicio._datos()["cnt"].loc[: pd.Timestamp(DIA) + pd.Timedelta(hours=5)]
    with pytest.raises(ValueError, match="futuro"):
        cargar_predictor("tcn", "evaluacion").predecir_dia(DIA, d["pronostico"], futuro, d["feriado"])
