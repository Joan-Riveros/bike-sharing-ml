"""Pestaña 1: «Reproducir un día real» (modelo de evaluación, días del test)."""
import warnings

import gradio as gr
import pandas as pd

from app import comun
from src import servicio


def reproducir_dia(fecha) -> dict:
    """Predice un día del test con el modelo de evaluación y lo compara con lo real.

    Devuelve ``tabla`` (hora por hora), ``metricas`` (dict), ``figura`` y ``avisos`` (lista de textos).
    ``ValueError`` si la fecha no es del test.
    """
    f = comun.validar_fecha_test(fecha)
    d = servicio.datos_dia(f)
    with warnings.catch_warnings(record=True) as capturadas:
        warnings.simplefilter("always")
        out = servicio.cargar_predictor("lgbm", "evaluacion").predecir_dia(f, d["pronostico"], d["historial"], d["feriado"])
    pred, real = out["prediccion"].to_numpy(), d["real"].to_numpy()
    ok = ~pd.isna(real)
    n_ok = int(ok.sum())
    total_pred, total_real = float(pred.sum()), float(real[ok].sum())
    pred_ok = float(pred[ok].sum())
    metricas = {"rmsle": comun.rmsle_dia(real, pred), "total_predicho": total_pred, "total_real": total_real,
                "dif_pct": (pred_ok - total_real) / total_real * 100 if n_ok and total_real else float("nan"),
                "horas_con_registro": n_ok}
    tabla = pd.DataFrame({"Hora": out["hr"].to_numpy(), "Predicción": pred.round(0), "Real": real,
                          "Diferencia": (pred - real).round(0),
                          "Clima (1-4)": d["pronostico"]["weathersit"].to_numpy(), "Lags faltantes": out["lags_faltantes"].to_numpy()})
    avisos = []
    if n_ok < 24:
        avisos.append(f"Solo {n_ok} de 24 horas {'tiene' if n_ok == 1 else 'tienen'} registro en el dataset; RMSLE, total real y diferencia usan {'esa hora' if n_ok == 1 else 'esas horas'}.")
    n_imp = int(d["pronostico"]["clima_imputado"].sum())
    if n_imp:
        avisos.append(f"{n_imp} horas no tienen clima en el dataset: se interpoló entre las horas vecinas.")
    n_lag = int((out["lags_faltantes"] > 0).sum())
    if n_lag:
        avisos.append(f"{n_lag} {'hora tiene' if n_lag == 1 else 'horas tienen'} algún lag faltante (historial incompleto): la predicción pierde precisión.")
    avisos += sorted({str(w.message) for w in capturadas if issubclass(w.category, UserWarning)})
    fig = comun.figura_curvas(out["hr"], [("Predicción", pred, comun.COLOR_PRED, "linea"), ("Real", real, comun.COLOR_REAL, "tenue")],
                              f"Demanda del {f.date()} (modelo entrenado hasta 30/06/2012)")
    return {"fecha": f, "tabla": tabla, "metricas": metricas, "figura": fig, "avisos": avisos}


def texto_metricas(m: dict) -> str:
    """Resumen en Markdown de las métricas del día."""
    dif = "sin datos" if pd.isna(m["dif_pct"]) else f"{m['dif_pct']:+.1f} %"
    rmsle = "sin datos" if pd.isna(m["rmsle"]) else f"{m['rmsle']:.3f}"
    return (f"- **RMSLE del día:** {rmsle}\n- **Total predicho (24 h):** {comun.miles(m['total_predicho'])} bicicletas\n"
            f"- **Total real ({m['horas_con_registro']} h con registro):** {comun.miles(m['total_real'])} bicicletas\n"
            f"- **Diferencia (predicho frente a real, mismas horas):** {dif}")


def _para_ui(fecha):
    try:
        r = reproducir_dia(fecha)
    except ValueError as e:
        return None, "", pd.DataFrame(), f"**{e}**"
    return r["figura"], texto_metricas(r["metricas"]), r["tabla"], "\n".join(f"- {a}" for a in r["avisos"])


def construir(demo=None) -> None:
    """Arma los componentes de la pestaña dentro del ``gr.Blocks`` actual."""
    gr.Markdown("Elija un día del test (2012-07-01 a 2012-12-31) y compare lo que el modelo predice con lo que pasó.")
    gr.Markdown(comun.AVISO_FIJO)
    with gr.Row():
        fecha = gr.DateTime(label="Fecha (AAAA-MM-DD)", include_time=False, type="string", value=comun.EJEMPLOS["Día normal"])
        boton = gr.Button("Reproducir", variant="primary")
    with gr.Row():
        botones = {nombre: gr.Button(nombre, size="sm") for nombre in comun.EJEMPLOS}
    figura = gr.Plot(label="Predicción frente a real")
    metricas = gr.Markdown()
    avisos = gr.Markdown()
    tabla = gr.Dataframe(label="Hora por hora", interactive=False)
    salidas = [figura, metricas, tabla, avisos]
    boton.click(_para_ui, fecha, salidas)
    for nombre, b in botones.items():
        b.click(lambda n=nombre: comun.EJEMPLOS[n], None, fecha).then(_para_ui, fecha, salidas)
