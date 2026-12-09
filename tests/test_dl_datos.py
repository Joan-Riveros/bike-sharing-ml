"""Pruebas de los datos secuenciales de las redes (S6-T1). Rápidas: no entrenan ninguna red."""
import numpy as np
import pandas as pd
import pytest

from config.config import CONFIG
from src.data_loader import load_data, temporal_split, separar_xy
from src.dl import datos as dd
from src.evaluate import filas_validacion, validar_oof


@pytest.fixture(scope="module")
def train():
    tr, _ = temporal_split(load_data())
    X, y = separar_xy(tr)
    return X, np.asarray(y, float)


@pytest.fixture(scope="module")
def folds(train):
    X, y = train
    return {k: dd.dias_fold(X, y, k) for k in range(1, 6)}


def test_tabla_horaria():
    t = dd.tabla_horaria()
    assert len(t) == 17544 and t["cnt"].isna().sum() == 165 and t["clima_imputado"].sum() == 165
    assert not t[dd.NUMERICAS].isna().any().any()
    assert not (set(t.columns) & dd.PROHIBIDAS)


def test_forma_tensores_y_categoricas(train, folds):
    dias_tr, _ = folds[3]
    esc = dd.EscaladorFold().fit(dias_tr)
    t, ds = dd.muestras(dias_tr, esc)
    n = len(dias_tr)
    assert t["hist"].shape == (n, 336, 2) and t["y"].shape == (n, 24) and t["y_mask"].shape == (n, 24)
    assert t["fut_num"].shape == (n, 24, 4) and t["fut_cat"].shape == (n, 24, 9)
    assert str(t["hist"].dtype) == "torch.float32" and str(t["fut_cat"].dtype) == "torch.int64"
    for j, c in enumerate(dd.CATEGORICAS):
        assert t["fut_cat"][..., j].min() >= 0 and t["fut_cat"][..., j].max() < dd.CARDINALIDADES[c]
    assert len(ds) == n and ds[0]["hist"].shape == (336, 2)


def test_historial_solo_pasado():
    """El historial de cada muestra coincide con las horas previas a d y nada más (fechas reales, con huecos)."""
    tabla = dd.tabla_horaria()
    dias = pd.DatetimeIndex(["2011-01-05", "2011-06-15", "2012-03-10", "2012-06-30"])
    esc = dd.EscaladorFold().fit(pd.date_range("2011-02-01", "2011-12-31"))
    t = esc.transform(dias)
    for j, d in enumerate(dias):
        previo = tabla["cnt"].loc[d - pd.Timedelta(hours=336): d - pd.Timedelta(hours=1)]
        obs = previo.notna().to_numpy()
        mask = t["hist"][j, :, 1].numpy()
        assert np.array_equal(mask[-len(previo):].astype(bool), obs)
        esperado = (np.log1p(previo.to_numpy()) - esc.media_hist) / esc.std_hist
        assert np.allclose(t["hist"][j, -len(previo):, 0].numpy()[obs], esperado[obs], atol=1e-5)
        assert (t["hist"][j, :, 0].numpy()[mask == 0] == 0).all()
    # modificar el futuro (el propio día d) no cambia el historial
    t2 = esc.transform(dias, tabla.assign(cnt=np.where(tabla.index.normalize().isin(dias), 999.0, tabla["cnt"])))
    assert np.array_equal(t["hist"].numpy(), t2["hist"].numpy())
    # el primer día no tiene historial
    t0 = esc.transform(pd.DatetimeIndex(["2011-01-01"]))
    assert t0["hist"].abs().sum() == 0


def test_dias_train_anteriores_al_gap_y_val_reproduce_filas(train, folds):
    X, y = train
    ref = filas_validacion(X, y)
    for k, (dias_tr, dias_val) in folds.items():
        g = ref[ref["fold"] == k]
        inicio_val = g["fecha_hora"].min()
        i0 = X.index.get_loc(inicio_val)
        ultima_train = X.index[i0 - CONFIG["lgbm"]["gap_con_lags"] - 1]
        assert (dias_tr + pd.Timedelta(hours=23)).max() <= ultima_train
        assert dias_tr.max() + pd.Timedelta(hours=23) < inicio_val - pd.Timedelta(hours=CONFIG["lgbm"]["gap_con_lags"] - 1)
        assert dias_tr.is_monotonic_increasing and dias_val.is_monotonic_increasing
        # horas de los días de validación recortadas a las horas con dato en el fold = filas del fold
        horas = pd.DatetimeIndex((dias_val.to_numpy()[:, None] + pd.to_timedelta(np.arange(24), unit="h").to_numpy()).ravel())
        recortadas = horas[horas.isin(g["fecha_hora"])]
        assert recortadas.equals(pd.DatetimeIndex(g["fecha_hora"]))
        assert dias_val.min() == inicio_val.normalize() and dias_val.max() == g["fecha_hora"].max().normalize()


def test_a_oof_trivial_pasa_validar_oof(train, folds):
    X, y = train
    partes = []
    for k, (dias_tr, dias_val) in folds.items():
        horas_tr = dd.tabla_horaria().loc[dias_tr[0]: dias_tr[-1] + pd.Timedelta(hours=23), "cnt"].dropna()
        media = np.log1p(horas_tr).mean()
        partes.append(dd.a_oof(np.full((len(dias_val), 24), media), dias_val, k, X, y, "trivial"))
    oof = pd.concat(partes, ignore_index=True)
    validar_oof(oof, X, y)
    assert len(oof) == 7300
    # variante con dict por día
    k = 2
    dias_val = folds[k][1]
    d = {dia: np.zeros(24) for dia in dias_val}
    assert len(dd.a_oof(d, dias_val, k, X, y, "trivial")) == 1460


def test_escalador_solo_usa_train(folds):
    dias_tr, dias_val = folds[2]
    tabla = dd.tabla_horaria()
    a = dd.EscaladorFold().fit(dias_tr, tabla)
    alterada = tabla.copy()
    en_val = alterada.index.normalize().isin(dias_val)
    alterada.loc[en_val, "cnt"] = 12345.0
    alterada.loc[en_val, dd.NUMERICAS] = 999.0
    b = dd.EscaladorFold().fit(dias_tr, alterada)
    for k, v in a.parametros.items():
        assert np.array_equal(v, b.parametros[k]), k
    # y sí cambia si se alteran días de train
    c = tabla.copy()
    c.loc[c.index.normalize().isin(dias_tr[:5]), dd.NUMERICAS] = 999.0
    assert not np.array_equal(a.media_num, dd.EscaladorFold().fit(dias_tr, c).media_num)


def test_early_stopping_cronologico(folds):
    dias_tr, dias_val = folds[4]
    fit, es = dd.separar_early_stopping(dias_tr, 0.1)
    assert len(fit) + len(es) == len(dias_tr) and fit.max() < es.min() and es.max() < dias_val.min()
    assert abs(len(es) - 0.1 * len(dias_tr)) <= 1


def test_clima_coincide_con_servicio_datos_dia():
    from src import servicio
    tabla = dd.tabla_horaria()
    faltan = tabla.index[tabla["clima_imputado"]].normalize().unique()
    assert len(faltan) >= 3
    for dia in faltan[[0, len(faltan) // 2, -1]]:
        d = servicio.datos_dia(dia)["pronostico"]
        t = tabla.loc[dia: dia + pd.Timedelta(hours=23)]
        for c in dd.NUMERICAS:
            assert np.allclose(d[c].to_numpy(), t[c].to_numpy()), (dia, c)
        assert np.array_equal(d["weathersit"].to_numpy(), t["weathersit_raw"].astype(int).to_numpy())
        assert np.array_equal(d["clima_imputado"].to_numpy(), t["clima_imputado"].to_numpy())
