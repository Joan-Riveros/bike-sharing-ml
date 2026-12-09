"""Pruebas rápidas de src/ensamble.py (S6-T5): pesos, equivalencia con un solo modelo y ausencia de fuga en los pesos anidados."""
import numpy as np
import pandas as pd

from src import ensamble as en


def _datos(n_por_fold=60, k=5, m=3, semilla=0):
    rng = np.random.default_rng(semilla)
    folds = np.repeat(np.arange(1, k + 1), n_por_fold)
    y_log = rng.normal(4, 1, size=len(folds))
    logs = np.column_stack([y_log + rng.normal(0, s, size=len(folds)) for s in (0.2, 0.4, 0.8)[:m]])
    return logs, y_log, folds


def test_pesos_suman_uno_y_no_negativos():
    logs, y_log, folds = _datos()
    w = en.ajustar_pesos(logs, y_log)
    assert abs(w.sum() - 1) < 1e-9 and (w >= 0).all()
    for v in en.pesos_anidados(logs, y_log, folds).values():
        assert abs(v.sum() - 1) < 1e-9 and (v >= 0).all()
    # el mejor modelo (menos ruido) recibe el mayor peso
    assert w.argmax() == 0


def test_un_solo_modelo_es_ese_modelo():
    logs, y_log, folds = _datos(m=1)
    pred, pesos = en.combinar_anidado(logs, y_log, folds)
    assert np.allclose(pred, np.expm1(logs[:, 0]))
    assert all(np.allclose(w, [1.0]) for w in pesos.values())
    assert np.allclose(en.combinar_log(logs, [1.0]), np.expm1(logs[:, 0]))


def test_fold_1_usa_pesos_iguales():
    logs, y_log, folds = _datos()
    assert np.allclose(en.pesos_anidados(logs, y_log, folds)[1], 1 / 3)


def test_pesos_del_fold_k_no_dependen_de_k_ni_posteriores():
    logs, y_log, folds = _datos()
    base = en.pesos_anidados(logs, y_log, folds)
    for k in range(2, 6):
        y2, l2 = y_log.copy(), logs.copy()
        i = folds >= k
        y2[i] += 5.0
        l2[i] = np.random.default_rng(9).normal(0, 3, size=l2[i].shape)
        alt = en.pesos_anidados(l2, y2, folds)
        assert np.allclose(alt[k], base[k]), f"los pesos del fold {k} cambiaron al alterar los folds {k}+"
        for j in range(1, k):
            assert np.allclose(alt[j], base[j])


def test_alinear_oof_detecta_filas_distintas():
    f = pd.date_range("2011-01-01", periods=10, freq="h")
    a = pd.DataFrame({"fecha_hora": f, "fold": 1, "y_true": 5.0, "pred": 4.0, "modelo": "a"})
    b = a.assign(modelo="b", pred=6.0)
    out = en.alinear_oof(["a", "b"], {"a": a, "b": b.iloc[::-1]})
    assert (out["a"]["fecha_hora"] == out["b"]["fecha_hora"]).all()
    c = b.copy(); c.loc[3, "fold"] = 2
    try:
        en.alinear_oof(["a", "b"], {"a": a, "b": c})
    except AssertionError:
        pass
    else:
        raise AssertionError("debio detectar folds distintos")


def test_promedio_igual_es_media_en_log():
    logs, y_log, _ = _datos()
    assert np.allclose(en.combinar_log(logs, en.pesos_iguales(3)), np.expm1(logs.mean(1)))
