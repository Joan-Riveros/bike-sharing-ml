"""Pruebas rápidas de los embeddings del día (S6-T6). Usan redes pequeñas sin entrenar o con pocas épocas."""
import numpy as np
import pandas as pd
import pytest
import torch

from config.config import CONFIG
from src.dl import datos as dd
from src.dl import embeddings as em
from src.dl.modelos import GRUDemanda

DIA = pd.Timestamp("2012-03-15")
RUTA_CSV = CONFIG["dir_reports"] / "parte2" / "embeddings_dia.csv"


@pytest.fixture(scope="module")
def base():
    tabla = dd.tabla_horaria()
    dias_fit = em.dias_entrenamiento()[20:80]
    esc = dd.EscaladorFold().fit(dias_fit, tabla)
    torch.manual_seed(0)
    gru = GRUDemanda(hidden=8, dim_cabeza=8)
    gru.eval()
    gru.escalador = esc
    return tabla, esc, gru, dias_fit


def _alterar(tabla, desde, columnas, factor=3.0):
    t = tabla.copy()
    t.loc[t.index >= desde, columnas] = t.loc[t.index >= desde, columnas] * factor + 1
    return t


def test_h_solo_depende_de_lo_anterior(base):
    """``h`` no cambia si se alteran la demanda de ese día o posteriores, ni el clima de cualquier día."""
    tabla, esc, gru, _ = base
    a = em.embeddings_dia(gru, esc, tabla, [DIA])
    b = em.embeddings_dia(gru, esc, _alterar(tabla, DIA, ["cnt"]), [DIA])
    assert np.array_equal(a["h"], b["h"])
    c = em.embeddings_dia(gru, esc, _alterar(tabla, tabla.index[0], ["temp_c", "hum_pct"]), [DIA])
    assert np.array_equal(a["h"], c["h"])
    # control: alterar la demanda de la víspera sí lo cambia
    d = em.embeddings_dia(gru, esc, _alterar(tabla, DIA - pd.Timedelta(days=1), ["cnt"]), [DIA])
    assert not np.allclose(a["h"], d["h"])


def test_dia_completo_usa_clima_del_dia_y_no_demanda_futura(base):
    tabla, esc, gru, _ = base
    a = em.embeddings_dia(gru, esc, tabla, [DIA])
    h = gru.hidden
    # alterar demanda del día y posteriores: el vector completo no cambia
    b = em.embeddings_dia(gru, esc, _alterar(tabla, DIA, ["cnt"]), [DIA])
    assert np.array_equal(a["dia_completo"], b["dia_completo"])
    # alterar el clima de los días posteriores (no el del día): tampoco cambia
    c = em.embeddings_dia(gru, esc, _alterar(tabla, DIA + pd.Timedelta(days=1), ["temp_c", "atemp_c"]), [DIA])
    assert np.array_equal(a["dia_completo"], c["dia_completo"])
    # alterar el clima del propio día: h igual, la parte de hora futura cambia
    t = tabla.copy()
    t.loc[(t.index >= DIA) & (t.index < DIA + pd.Timedelta(days=1)), "temp_c"] += 10.0
    d = em.embeddings_dia(gru, esc, t, [DIA])
    assert np.array_equal(a["dia_completo"][:, :h], d["dia_completo"][:, :h])
    assert not np.allclose(a["dia_completo"][:, h:], d["dia_completo"][:, h:])


def test_autoencoder_no_usa_el_futuro(base):
    tabla, esc, _, dias_fit = base
    ae = em.entrenar_autoencoder(dias_fit[:40], dias_fit[40:], esc, semilla=1, tabla=tabla, max_epocas=3)
    a = em.embedding_autoencoder(ae, esc, tabla, [DIA])
    assert a.shape == (1, em.DIM_AE)
    b = em.embedding_autoencoder(ae, esc, _alterar(tabla, DIA, ["cnt"]), [DIA])
    assert np.array_equal(a, b)
    c = em.embedding_autoencoder(ae, esc, _alterar(tabla, DIA - pd.Timedelta(days=1), ["cnt"]), [DIA])
    assert not np.allclose(a, c)


def test_incompletos_y_formas(base):
    tabla, esc, gru, _ = base
    r = em.embeddings_dia(gru, esc, tabla)
    assert r["h"].shape == (731, 8) and r["dia_completo"].shape == (731, 8 + gru.dim_hora)
    assert r["incompleto"].sum() == 14 and r["incompleto"][:14].all() and not r["incompleto"][14:].any()
    w = em.pesos_entidad(gru)
    assert w["hr"].shape[0] == 24 and w["weekday"].shape[0] == 7 and w["weathersit"].shape[0] == 3
    assert w["hr_workingday"].shape[0] == 48


def test_analogos_solo_busca_en_dias_anteriores():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(60, 5))
    C = rng.uniform(1, 100, size=(60, 24))
    N = C.mean(1)
    p1 = em.prediccion_analogos(Z, 40, C, N, k=3, desde=14)
    Z2, C2 = Z.copy(), C.copy()
    Z2[41:], C2[41:] = rng.normal(size=(19, 5)), rng.uniform(1, 100, size=(19, 24))  # el futuro cambia
    assert np.array_equal(p1, em.prediccion_analogos(Z2, 40, C2, N, k=3, desde=14))


def test_csv_exportado():
    df = pd.read_csv(RUTA_CSV, parse_dates=["fecha"])
    assert len(df) == 731 and df["fecha"].is_unique and df["fecha"].is_monotonic_increasing
    assert df["fecha"].iloc[0] == pd.Timestamp("2011-01-01") and df["fecha"].iloc[-1] == pd.Timestamp("2012-12-31")
    assert (df["es_train"].astype(bool) == (df["fecha"] <= em.ULTIMO_DIA_TRAIN)).all()
    assert df["es_train"].sum() == 547
    assert df["historial_incompleto"].sum() == 14 and df["historial_incompleto"].iloc[:14].all()
    cols = [c for c in df.columns if c.startswith("e") and c[1:].isdigit()]
    assert len(cols) >= 8 and df[cols].notna().all().all()
    assert not set(df.columns) & dd.PROHIBIDAS
