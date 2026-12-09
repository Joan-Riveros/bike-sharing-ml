"""Pruebas rápidas de la GRU, la TCN y su bucle de entrenamiento (S6-T2 y S6-T3). Usan tensores sintéticos pequeños salvo la de fuga."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.dl import datos as dd
from src.dl import entrenar as en
from src.dl.modelos import GRUDemanda, TCNDemanda, dim_embedding, perdida_enmascarada

CFG = {**en.CONFIG_GRU, "hidden": 8, "dim_cabeza": 8, "batch": 8, "max_epocas": 2, "paciencia": 15, "hilos": 2}


def _tensores(n=24, semilla=0, ventana=dd.VENTANA_HIST):
    g = torch.Generator().manual_seed(semilla)
    cat = torch.stack([torch.randint(0, dd.CARDINALIDADES[c], (n, dd.HORAS_DIA), generator=g) for c in dd.CATEGORICAS], -1)
    hr = torch.arange(dd.HORAS_DIA).float() / 24
    y = 4 + torch.sin(hr * 6.28).unsqueeze(0).expand(n, -1) + 0.1 * torch.randn(n, dd.HORAS_DIA, generator=g)
    return {"hist": torch.randn(n, ventana, 2, generator=g), "fut_num": torch.randn(n, dd.HORAS_DIA, 4, generator=g),
            "fut_cat": cat, "y": y, "y_mask": torch.ones(n, dd.HORAS_DIA)}


def test_forma_de_salida_y_embeddings():
    t = _tensores(5)
    m = GRUDemanda(hidden=8, dim_cabeza=8)
    out = m(t["hist"], t["fut_num"], t["fut_cat"])
    assert out.shape == (5, 24)
    assert m.embedding_dia(t["hist"]).shape == (5, 8)
    w = m.pesos_embeddings()
    assert set(w) == set(dd.CATEGORICAS)
    assert all(w[c].shape == (dd.CARDINALIDADES[c], dim_embedding(dd.CARDINALIDADES[c])) for c in w)
    m_sin_yr = GRUDemanda(hidden=8, dim_cabeza=8, excluir_categoricas=["yr"])
    assert set(m_sin_yr.pesos_embeddings()) == set(dd.CATEGORICAS) - {"yr"}
    assert m_sin_yr(t["hist"], t["fut_num"], t["fut_cat"]).shape == (5, 24)
    # cambiar solo la categórica excluida no altera la salida
    t2 = {k: v.clone() for k, v in t.items()}
    t2["fut_cat"][..., dd.CATEGORICAS.index("yr")] = 1 - t["fut_cat"][..., dd.CATEGORICAS.index("yr")]
    m_sin_yr.eval()
    assert torch.equal(m_sin_yr(t["hist"], t["fut_num"], t["fut_cat"]), m_sin_yr(t2["hist"], t2["fut_num"], t2["fut_cat"]))
    m0 = GRUDemanda(hidden=8, dim_cabeza=8, usar_historial=False)
    assert m0(t["hist"], t["fut_num"], t["fut_cat"]).shape == (5, 24)
    assert not any(n.startswith("gru") for n, _ in m0.named_parameters())


def test_sin_historial_ignora_la_secuencia():
    t = _tensores(4)
    m = GRUDemanda(hidden=8, dim_cabeza=8, usar_historial=False).eval()
    a = m(t["hist"], t["fut_num"], t["fut_cat"])
    b = m(torch.zeros_like(t["hist"]), t["fut_num"], t["fut_cat"])
    assert torch.allclose(a, b)


def test_perdida_enmascarada_ignora_horas_sin_dato():
    pred, y = torch.zeros(2, 24), torch.ones(2, 24)
    mask = torch.ones(2, 24)
    mask[:, 12:] = 0
    base = perdida_enmascarada(pred, y, mask)
    pred2 = pred.clone()
    pred2[:, 12:] = 1000.0                      # error enorme solo donde la máscara es 0
    assert torch.isclose(perdida_enmascarada(pred2, y, mask), base)
    assert torch.isclose(base, torch.tensor(1.0))
    assert perdida_enmascarada(pred, y, torch.zeros(2, 24)) == 0   # sin ninguna hora con dato no hay división por cero


def test_entrenar_dos_epocas_baja_la_perdida():
    t_fit, t_es = _tensores(32, 1), _tensores(8, 2)
    _, info = en.entrenar_red(t_fit, t_es, CFG, semilla=1)
    assert info["epocas"] == 2
    assert info["perdida_fit"][1] < info["perdida_fit"][0]


def test_misma_semilla_mismo_resultado():
    t_fit, t_es = _tensores(16, 1), _tensores(6, 2)
    m1, _ = en.entrenar_red(t_fit, t_es, CFG, semilla=7)
    m2, _ = en.entrenar_red(t_fit, t_es, CFG, semilla=7)
    m3, _ = en.entrenar_red(t_fit, t_es, CFG, semilla=8)
    p1, p2, p3 = (en.predecir(m, t_es) for m in (m1, m2, m3))
    assert torch.equal(p1, p2)
    assert not torch.equal(p1, p3)


def test_early_stopping_restaura_el_mejor_estado():
    t_fit, t_es = _tensores(16, 1), _tensores(6, 2)
    cfg = {**CFG, "max_epocas": 6, "paciencia": 1, "lr": 0.5}     # lr enorme: la pérdida de es sube y se detiene pronto
    m, info = en.entrenar_red(t_fit, t_es, cfg, semilla=3)
    mejor = min(info["perdida_es"])
    p = en.predecir(m, t_es)
    assert abs(float(perdida_enmascarada(p, t_es["y"], t_es["y_mask"])) - mejor) < 1e-5
    assert info["perdida_es"][info["mejor_epoca"] - 1] == mejor


@pytest.mark.parametrize("k", [1, 3, 5])
def test_early_stopping_no_usa_dias_de_validacion(k):
    f = en.preparar_fold(k)
    dias_train = set(f["dias_train"])
    assert set(f["dias_es"]) <= dias_train and set(f["dias_fit"]) <= dias_train
    assert not (set(f["dias_es"]) & set(f["dias_val"])) and not (set(f["dias_fit"]) & set(f["dias_val"]))
    assert f["dias_es"].max() < f["dias_val"].min()
    assert len(f["dias_es"]) == max(1, round(len(f["dias_train"]) * 0.1))

# ---------------------------------------------------------------- TCN (S6-T3)
CFG_TCN = {**en.CONFIG_TCN, "hidden": 8, "canales": 4, "dim_cabeza": 8, "batch": 8, "max_epocas": 2, "hilos": 2,
           "dilataciones": [1, 2, 4]}


def test_gru_sigue_dando_lo_mismo_tras_generalizar_el_bucle():
    """Valores de referencia obtenidos con el bucle de S6-T2 (antes de agregar ``arquitectura``)."""
    t_fit, t_es = _tensores(16, 1), _tensores(6, 2)
    m, info = en.entrenar_red(t_fit, t_es, CFG, semilla=7)
    assert isinstance(m, GRUDemanda) and CFG["arquitectura"] == "gru"
    assert info["perdida_fit"] == pytest.approx([0.5532534718513489, 0.5432602763175964], abs=1e-6)
    assert info["perdida_es"] == pytest.approx([0.5370388627052307, 0.5345218181610107], abs=1e-6)
    assert float(en.predecir(m, t_es).double().sum()) == pytest.approx(581.411535024643, abs=1e-3)


def test_tcn_forma_de_salida_y_embeddings():
    t = _tensores(5)
    m = TCNDemanda()
    out = m(t["hist"], t["fut_num"], t["fut_cat"])
    assert out.shape == (5, 24)
    assert m.embedding_dia(t["hist"]).shape == (5, 64)
    assert set(m.pesos_embeddings()) == set(dd.CATEGORICAS)
    m_sin_yr = TCNDemanda(excluir_categoricas=["yr"])
    assert set(m_sin_yr.pesos_embeddings()) == set(dd.CATEGORICAS) - {"yr"}
    t2 = {k: v.clone() for k, v in t.items()}
    t2["fut_cat"][..., dd.CATEGORICAS.index("yr")] = 1 - t["fut_cat"][..., dd.CATEGORICAS.index("yr")]
    m_sin_yr.eval()
    assert torch.equal(m_sin_yr(t["hist"], t["fut_num"], t["fut_cat"]), m_sin_yr(t2["hist"], t2["fut_num"], t2["fut_cat"]))
    # mismos embeddings que la GRU con la misma configuración de categóricas
    g = GRUDemanda(excluir_categoricas=["yr"])
    assert {c: w.shape for c, w in g.pesos_embeddings().items()} == {c: w.shape for c, w in m_sin_yr.pesos_embeddings().items()}
    assert g.dim_hora == m_sin_yr.dim_hora


def test_tcn_campo_receptivo_cubre_336_horas():
    m = TCNDemanda()
    assert m.campo_receptivo == 509 >= dd.VENTANA_HIST
    m.eval()
    hist = torch.randn(1, dd.VENTANA_HIST, 2)
    ult = lambda h: m.secuencia(h)[..., -1]
    for pos in (0, 1, dd.VENTANA_HIST // 2):          # incluso la primera hora de la ventana alcanza al último paso
        h2 = hist.clone(); h2[0, pos] += 5.0
        assert (ult(h2) - ult(hist)).abs().max() > 0, f"la hora {pos} del historial no llega al último paso"
    # un campo receptivo corto (dilataciones 1, 2, 4 = 29 h) no ve el comienzo de la ventana
    corto = TCNDemanda(dilataciones=(1, 2, 4)).eval()
    assert corto.campo_receptivo == 29
    h2 = hist.clone(); h2[0, 0] += 5.0
    assert torch.equal(corto.secuencia(h2)[..., -1], corto.secuencia(hist)[..., -1])


def test_tcn_es_causal():
    m = TCNDemanda().eval()
    hist = torch.randn(2, dd.VENTANA_HIST, 2)
    base = m.secuencia(hist)
    t0 = 200
    h2 = hist.clone(); h2[:, t0:] += torch.randn(2, dd.VENTANA_HIST - t0, 2) * 3     # cambia solo desde t0
    nuevo = m.secuencia(h2)
    assert torch.equal(base[..., :t0], nuevo[..., :t0])                                # el pasado no cambia
    assert (base[..., t0:] - nuevo[..., t0:]).abs().max() > 0


def test_tcn_entrena_reproducible_y_crear_modelo():
    t_fit, t_es = _tensores(16, 1), _tensores(6, 2)
    m1, info = en.entrenar_red(t_fit, t_es, CFG_TCN, semilla=7)
    m2, _ = en.entrenar_red(t_fit, t_es, CFG_TCN, semilla=7)
    assert isinstance(m1, TCNDemanda) and info["epocas"] == 2
    assert info["perdida_fit"][1] < info["perdida_fit"][0]
    assert torch.equal(en.predecir(m1, t_es), en.predecir(m2, t_es))
    assert en.crear_modelo({**CFG, "arquitectura": "gru"}).__class__ is GRUDemanda
    with pytest.raises(AssertionError):
        en.crear_modelo({**CFG, "arquitectura": "otra"})
