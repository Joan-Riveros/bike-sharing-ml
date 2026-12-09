"""Mide el costo de producciÃ³n de los componentes del ensamble de S6-T5 (ficha 30): tamaÃ±o y latencia de inferencia por dÃ­a en CPU.

Usa el cÃ³digo existente sin tocarlo: ``src.predict`` (LightGBM), ``src.dl`` (TCN con la arquitectura sin entrenar: el costo no
depende de los pesos) y ``Chronos2Pipeline.predict_df`` con los mismos argumentos que ``notebooks/12_chronos.ipynb``.
No entrena nada ni usa el test: el dÃ­a de ejemplo es de validaciÃ³n (2012-03-15, fold 4).
Escribe ``reports/parte2/S6-T5_costo.json``, que lee el notebook 11.

Uso (desde la raÃ­z): python scripts/medir_costo_S6_T5.py [--hilos 2 8]
"""
import argparse
import io
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from config.config import CONFIG
from src import predict
from src.dl import datos as dd, entrenar as en
from src.servicio import _datos, datos_dia

DIA = pd.Timestamp("2012-03-15")          # dentro de la validaciÃ³n (fold 4); no es del test
RUTA = CONFIG["dir_reports"] / "parte2" / "S6-T5_costo.json"
COV = ["temp", "atemp", "hum", "windspeed", "weathersit", "hr", "weekday", "workingday", "holiday"]


def mediana_ms(f, n: int = 30, calentar: int = 3) -> dict:
    for _ in range(calentar):
        f()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        ts.append((time.perf_counter() - t0) * 1000)
    return {"mediana_ms": round(float(np.median(ts)), 2), "maximo_ms": round(float(np.max(ts)), 2), "n": n}


def costo_lgbm(hilos: int) -> dict:
    ruta = RAIZ / "models" / "lgbm_final.joblib"
    import joblib
    paquete = joblib.load(ruta)
    d = datos_dia(DIA)
    pipe = paquete["pipeline"]
    pipe.named_steps["modelo"].set_params(n_jobs=hilos)
    f = lambda: predict.predecir_dia(DIA, d["pronostico"], d["historial"], d["feriado"], modelo=paquete)
    return {"tamano_mb_por_modelo": round(ruta.stat().st_size / 1e6, 2), "latencia_dia_por_modelo": mediana_ms(f, n=30)}


def costo_tcn(hilos: int) -> dict:
    torch.set_num_threads(hilos)
    cfg = en.VARIANTES["tcn"]
    m = en.crear_modelo(cfg).eval()
    f5 = en.preparar_fold(5)
    esc = dd.EscaladorFold().fit(f5["dias_fit"])
    t_uno, _ = dd.muestras(f5["dias_val"][:1], esc)
    buf = io.BytesIO(); torch.save(m.state_dict(), buf)

    def f():
        with torch.no_grad():
            m(t_uno["hist"], t_uno["fut_num"], t_uno["fut_cat"])
    prep = mediana_ms(lambda: dd.muestras(f5["dias_val"][:1], esc), n=10)
    return {"parametros": int(sum(p.numel() for p in m.parameters())), "tamano_mb_por_red": round(buf.getbuffer().nbytes / 1e6, 3),
            "latencia_dia_por_red": mediana_ms(f, n=50), "preparar_dia_ms": prep["mediana_ms"]}


def costo_chronos(hilos: int) -> dict:
    from chronos import Chronos2Pipeline
    torch.set_num_threads(hilos)
    t0 = time.perf_counter()
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    t_carga = time.perf_counter() - t0
    datos = _datos()
    f = DIA
    i0 = datos.index.get_loc(f)
    ctx = datos.iloc[i0 - 1008: i0]
    fut = datos.iloc[i0: i0 + 24]
    assert ctx.index.max() < f
    c = pd.DataFrame({"item_id": "d", "timestamp": ctx.index, "target": ctx["cnt"].to_numpy()}); c[COV] = ctx[COV].to_numpy()
    ff = pd.DataFrame({"item_id": "d", "timestamp": fut.index}); ff[COV] = fut[COV].to_numpy()
    n_par = int(sum(p.numel() for p in pipe.model.parameters()))
    peso_mb = round(sum(p.numel() * p.element_size() for p in pipe.model.parameters()) / 1e6, 1)

    def g():
        pipe.predict_df(c, future_df=ff, prediction_length=24, quantile_levels=[0.5], target="target", batch_size=256, context_length=1008)
    return {"parametros": n_par, "pesos_memoria_mb": peso_mb, "carga_s": round(t_carga, 1), "latencia_dia": mediana_ms(g, n=8, calentar=2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hilos", type=int, nargs="+", default=[2, 8], help="hilos de torch/LightGBM a medir (2 aproxima un Space CPU basico)")
    args = ap.parse_args()
    salida = {"dia_ejemplo": str(DIA.date()), "cpu": platform.processor() or platform.machine(), "nucleos_logicos": os.cpu_count(),
              "torch": torch.__version__, "por_hilos": {}}
    for h in args.hilos:
        print(f"== {h} hilos")
        r = {"lgbm": costo_lgbm(h), "tcn": costo_tcn(h), "chronos2": costo_chronos(h)}
        salida["por_hilos"][str(h)] = r
        print(json.dumps(r, indent=1))
    try:
        import psutil
        salida["rss_mb_al_final"] = round(psutil.Process().memory_info().rss / 1e6)
    except ImportError:
        pass
    RUTA.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    print(RUTA.relative_to(RAIZ))


if __name__ == "__main__":
    main()

