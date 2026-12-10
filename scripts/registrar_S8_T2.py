"""Registra en MLflow la evaluación final en test de S8-T2 (lo ejecuta el PO en el repositorio principal).

Lee ``reports/parte2/S8-T2_predicciones_test.csv`` (generado por ``scripts/predecir_test_S8_T2.py``, una sola pasada) y crea tres
ejecuciones en el experimento ``parte2-test-final``: ``ensamble`` (candidato C de la ficha 34), ``lgbm_semillas`` y ``lgbm``
(Parte I). Cada una lleva las métricas con prefijo ``test_`` y, como artefacto, sus predicciones de test.

    python scripts/registrar_S8_T2.py --dry-run     # muestra lo que registraría, sin tocar MLflow
    python scripts/registrar_S8_T2.py               # registra y devuelve los run_id (citarlos en la ficha 35)

Las cifras no eligen nada: el candidato se congeló en la ficha 34 antes de ver el test.
"""
import argparse
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import numpy as np
import pandas as pd

from config.config import CONFIG
from src.data_loader import load_data
from src.ensamble import bootstrap_dif
from src.evaluate import calcular_metricas, rmsle

CSV = RAIZ / "reports" / "parte2" / "S8-T2_predicciones_test.csv"
MODELOS = {"ensamble": ("pred_ensamble", "ensamble"), "lgbm_semillas": ("pred_lgbm_semillas", "lgbm_semillas"), "lgbm": ("pred_lgbm", "lgbm")}
PROTOCOLO = "test jul-dic 2012 una sola vez"
MESES = {"jul": "2012-07", "ago": "2012-08", "sep": "2012-09", "oct": "2012-10", "nov": "2012-11", "dic": "2012-12"}


def cargar() -> pd.DataFrame:
    if not CSV.exists():
        sys.exit(f"Falta {CSV}. Se genera con: python scripts/predecir_test_S8_T2.py")
    P = pd.read_csv(CSV, parse_dates=["fecha_hora"]).set_index("fecha_hora")
    meta = load_data().loc[P.index, ["workingday", "holiday", "weathersit"]]
    P["tipo"] = np.where(meta["holiday"] == 1, "feriado", np.where(meta["workingday"] == 1, "laboral", "fin_de_semana"))
    P["clima"] = meta["weathersit"].clip(upper=3).astype(int)
    P["mes"] = P.index.to_period("M").astype(str)
    return P


def metricas_modelo(P: pd.DataFrame, col: str) -> dict:
    """Métricas globales y de análisis con prefijo ``test_``."""
    y, p = P["y_true"].to_numpy(), P[col].to_numpy()
    m = {f"test_{k}": v for k, v in calcular_metricas(y, p).items()}
    e = np.log1p(y) - np.log1p(np.clip(p, 0, None))
    m["test_sesgo_log"] = float(e.mean())
    m["test_pred_sobre_real"] = float(p.sum() / y.sum())
    m["test_pct_subestima_20"] = float((p < 0.8 * y).mean() * 100)
    m["test_pct_sobrestima_20"] = float((p > 1.2 * y).mean() * 100)
    m["test_horas"] = float(len(P))
    m["test_horas_respaldo"] = float(P["respaldo"].sum())
    for nombre, mes in MESES.items():
        g = P[P["mes"] == mes]
        m[f"test_rmsle_{nombre}"] = rmsle(g["y_true"], g[col])
    for tipo in ("laboral", "fin_de_semana", "feriado"):
        g = P[P["tipo"] == tipo]
        m[f"test_rmsle_{tipo}"] = rmsle(g["y_true"], g[col])
    for c in (1, 2, 3):
        g = P[P["clima"] == c]
        m[f"test_rmsle_clima_{c}"] = rmsle(g["y_true"], g[col])
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="no toca MLflow: solo muestra lo que registraría")
    a = ap.parse_args()
    P = cargar()
    ref = P[["y_true", "pred_lgbm"]].rename(columns={"pred_lgbm": "pred"}).reset_index()
    resumen = {}
    for nombre, (col, tag_modelo) in MODELOS.items():
        m = metricas_modelo(P, col)
        if nombre != "lgbm":                         # diferencia frente a lgbm (Parte I), bootstrap por días, 2 000 réplicas, semilla 42
            ex = P[["y_true", col]].rename(columns={col: "pred"}).reset_index()
            d, lo, hi, pm = bootstrap_dif(ex, ref, n_rep=2000, semilla=42)
            m.update({"test_dif_rmsle_vs_lgbm": d, "test_dif_rmsle_vs_lgbm_lo95": lo, "test_dif_rmsle_vs_lgbm_hi95": hi, "test_p_mejor_que_lgbm": pm})
        resumen[nombre] = (tag_modelo, col, m)

    with tempfile.TemporaryDirectory() as tmp:
        rutas = {}
        for nombre, (_, col, _) in resumen.items():
            ruta = Path(tmp) / f"S8-T2_predicciones_test_{nombre}.csv"
            P[["y_true", col, "respaldo"]].rename(columns={col: "pred"}).reset_index().to_csv(ruta, index=False)
            rutas[nombre] = ruta
        for nombre, (tag_modelo, col, m) in resumen.items():
            tags = {"tarea": "S8-T2", "ficha": "35", "modelo": tag_modelo, "protocolo": PROTOCOLO}
            params = {"candidato": "ficha 34: lgbm_semillas + chronos2 + tcn, pesos 1/3 en log, respaldo lgbm_sin_lags" if nombre == "ensamble" else col,
                      "n_horas_test": len(P), "bootstrap": "por dias, 2000 replicas, semilla 42"}
            print(f"experimento: parte2-test-final | ejecución: {nombre}")
            print("tags:", tags)
            for k in ("test_rmsle", "test_rmse", "test_mae", "test_r2"):
                print(f"  {k}: {m[k]:.4f}")
            print(f"  ... y {len(m) - 4} métricas más de análisis (mes, tipo de día, clima, sesgo, bootstrap)")
            print("artefacto:", rutas[nombre].name)
            if a.dry_run:
                continue
            from src.tracking import registrar_ejecucion
            run_id = registrar_ejecucion(nombre=nombre, experimento="parte2-test-final", tags=tags, params=params,
                                         metricas=m, artefactos=[rutas[nombre]])
            print(f"run_id {nombre}: {run_id}")
    if a.dry_run:
        print("--dry-run: no se registró nada.")


if __name__ == "__main__":
    main()
