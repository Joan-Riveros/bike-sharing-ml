"""Pestaña 1: «Reproducir un día real» (modelo de evaluación, días del test)."""
import warnings

import gradio as gr
import pandas as pd

from app import comun
from app.pestanas import tarjetas
from src import servicio


# Modelos que se pueden superponer a la curva de LightGBM: etiqueta de la casilla -> nombre en ``servicio``
EXTRAS = {"GRU": "gru", "TCN": "tcn", "Chronos-2": "chronos2", "Ensamble": "ensamble"}
COLORES_EXTRA = {"GRU": "#7570b3", "TCN": "#1b9e77", "Chronos-2": "#e6ab02", "Ensamble": "#d62728"}
NOTA_ENSAMBLE = ("**Ensamble:** promedio en escala log de LightGBM (5 semillas), Chronos-2 y TCN (ficha 30). "
                 "GRU y TCN se entrenaron con los mismos datos hasta el 30/06/2012; Chronos-2 no se reentrena.")


def extras_disponibles() -> list:
    """Etiquetas de ``EXTRAS`` cuyo predictor existe en este entorno (pesos y librerías presentes)."""
    ok = set(servicio.predictores_disponibles("evaluacion"))
    return [e for e, n in EXTRAS.items() if n in ok]


def detalle_no_disponibles() -> str:
    """Una línea por modelo extra que no se puede ofrecer, con el motivo; cadena vacía si están todos."""
    motivos = servicio.motivos_no_disponibles("evaluacion")
    return "\n".join(f"- **{e}** no disponible: {motivos[n]}" for e, n in EXTRAS.items() if n in motivos)


def texto_no_disponibles() -> str:
    """Aviso de despliegue y, debajo, el detalle de motivos; cadena vacía si están todos los modelos."""
    lista = detalle_no_disponibles()
    return f"{comun.aviso_despliegue_ligero()}\n\n{lista}" if lista else ""


def reproducir_dia(fecha, extras=()) -> dict:
    """Predice un día del test con el modelo de evaluación y lo compara con lo real.

    ``extras``: etiquetas de ``EXTRAS`` ("GRU", "TCN", "Chronos-2", "Ensamble") para superponer sus curvas a la de LightGBM.
    Devuelve ``tabla`` (hora por hora, con una columna por modelo extra), ``comparacion`` (RMSLE y total del día de cada modelo),
    ``metricas`` (dict, las de LightGBM), ``figura`` y ``avisos`` (lista de textos). ``ValueError`` si la fecha no es del test
    o si una etiqueta de ``extras`` no existe. Un extra no disponible no falla: se omite y se avisa.
    """
    f = comun.validar_fecha_test(fecha)
    desconocidos = [e for e in extras if e not in EXTRAS]
    if desconocidos:
        raise ValueError(f"Modelo desconocido: {desconocidos}. Opciones: {list(EXTRAS)}")
    d = servicio.datos_dia(f)
    with warnings.catch_warnings(record=True) as capturadas:
        warnings.simplefilter("always")
        out = servicio.cargar_predictor("lgbm", "evaluacion").predecir_dia(f, d["pronostico"], d["historial"], d["feriado"])
    pred, real = out["prediccion"].to_numpy(), d["real"].to_numpy()
    salidas_extra, avisos_extra = {}, []
    motivos = servicio.motivos_no_disponibles("evaluacion")
    for e in extras:
        if EXTRAS[e] in motivos:
            avisos_extra.append(f"{e} no está disponible: {motivos[EXTRAS[e]]}.")
            continue
        with warnings.catch_warnings(record=True) as cap_e:
            warnings.simplefilter("always")
            salidas_extra[e] = servicio.cargar_predictor(EXTRAS[e], "evaluacion").predecir_dia(f, d["pronostico"], d["historial"], d["feriado"])
        capturadas += cap_e
    ok = ~pd.isna(real)
    n_ok = int(ok.sum())
    total_pred, total_real = float(pred.sum()), float(real[ok].sum())
    pred_ok = float(pred[ok].sum())
    metricas = {"rmsle": comun.rmsle_dia(real, pred), "total_predicho": total_pred, "total_real": total_real,
                "dif_pct": (pred_ok - total_real) / total_real * 100 if n_ok and total_real else float("nan"),
                "horas_con_registro": n_ok}
    cols = {"Hora": out["hr"].to_numpy(), "Predicción": pred.round(0), "Real": real, "Diferencia": (pred - real).round(0)}
    for e, o in salidas_extra.items():
        cols[f"Predicción {e}"] = o["prediccion"].to_numpy().round(0)
    cols["Clima (1-4)"] = d["pronostico"]["weathersit"].to_numpy()
    cols["Lags faltantes"] = out["lags_faltantes"].to_numpy()
    tabla = pd.DataFrame(cols)
    filas = [{"Modelo": "LightGBM", "RMSLE del día": round(metricas["rmsle"], 3), "Total predicho (24 h)": round(total_pred)}]
    filas += [{"Modelo": e, "RMSLE del día": round(comun.rmsle_dia(real, o["prediccion"].to_numpy()), 3),
               "Total predicho (24 h)": round(float(o["prediccion"].sum()))} for e, o in salidas_extra.items()]
    comparacion = pd.DataFrame(filas)
    avisos = list(avisos_extra)
    if n_ok < 24:
        avisos.append(f"Solo {n_ok} de 24 horas {'tiene' if n_ok == 1 else 'tienen'} registro en el dataset; RMSLE, total real y diferencia usan {'esa hora' if n_ok == 1 else 'esas horas'}.")
    n_imp = int(d["pronostico"]["clima_imputado"].sum())
    if n_imp:
        avisos.append(f"{n_imp} horas no tienen clima en el dataset: se interpoló entre las horas vecinas.")
    n_lag = int((out["lags_faltantes"] > 0).sum())
    if n_lag:
        avisos.append(f"{n_lag} {'hora tiene' if n_lag == 1 else 'horas tienen'} algún lag faltante (historial incompleto): la predicción pierde precisión.")
    for nombre, o in [("LightGBM", out), *salidas_extra.items()]:
        n_resp = int(o["respaldo"].sum()) if "respaldo" in o else 0
        if n_resp:
            avisos.append(f"{nombre}: {n_resp} {'hora' if n_resp == 1 else 'horas'} sin ningún lag; se usó el LightGBM sin lags como respaldo.")
    avisos += sorted({str(w.message) for w in capturadas if issubclass(w.category, UserWarning)})
    series = [("LightGBM", pred, comun.COLOR_PRED, "linea")]
    series += [(e, o["prediccion"].to_numpy(), COLORES_EXTRA[e], "linea") for e, o in salidas_extra.items()]
    series.append(("Real", real, comun.COLOR_REAL, "tenue"))
    fig = comun.figura_curvas(out["hr"], series, f"Demanda del {f.date()} (modelos entrenados hasta 30/06/2012)")
    return {"fecha": f, "tabla": tabla, "comparacion": comparacion, "metricas": metricas, "figura": fig, "avisos": avisos}


def texto_metricas(m: dict) -> str:
    """Resumen en Markdown de las métricas del día."""
    dif = "sin datos" if pd.isna(m["dif_pct"]) else f"{m['dif_pct']:+.1f} %"
    rmsle = "sin datos" if pd.isna(m["rmsle"]) else f"{m['rmsle']:.3f}"
    return (f"- **RMSLE del día:** {rmsle}\n- **Total predicho (24 h):** {comun.miles(m['total_predicho'])} bicicletas\n"
            f"- **Total real ({m['horas_con_registro']} h con registro):** {comun.miles(m['total_real'])} bicicletas\n"
            f"- **Diferencia (predicho frente a real, mismas horas):** {dif}")


def cifras(m: dict) -> list:
    """Pares ``(valor, etiqueta)`` de las tarjetas del día (mismas cifras y redondeos que ``texto_metricas``)."""
    dif = "sin datos" if pd.isna(m["dif_pct"]) else f"{m['dif_pct']:+.1f} %"
    rmsle = "sin datos" if pd.isna(m["rmsle"]) else f"{m['rmsle']:.3f}"
    return [(rmsle, "RMSLE del día"), (comun.miles(m["total_predicho"]), "Total predicho (24 h)"),
            (comun.miles(m["total_real"]), f"Total real ({m['horas_con_registro']} h con registro)"), (dif, "Diferencia predicho frente a real")]


def _para_ui(fecha, extras=()):
    try:
        r = reproducir_dia(fecha, extras or ())
    except ValueError as e:
        return (*tarjetas.tarjetas_vacias(4), None, "", pd.DataFrame(), pd.DataFrame(), f"**{e}**")
    return (*tarjetas.html_tarjetas(cifras(r["metricas"])), r["figura"], texto_metricas(r["metricas"]), r["comparacion"], r["tabla"],
            "\n".join(f"- {a}" for a in r["avisos"]))


def construir(demo=None) -> None:
    """Arma los componentes de la pestaña dentro del ``gr.Blocks`` actual."""
    gr.Markdown("Elija un día del test (2012-07-01 a 2012-12-31) y compare lo que el modelo predice con lo que pasó. "
                "Puede superponer otros modelos a la curva de LightGBM.")
    with gr.Accordion("Cómo leer esta pestaña", open=False):
        gr.Markdown(comun.AVISO_FIJO)
        gr.Markdown(NOTA_ENSAMBLE)
    with gr.Row():
        fecha = gr.DateTime(label="Fecha (AAAA-MM-DD)", include_time=False, type="string", value=comun.EJEMPLOS["Día normal"])
        boton = gr.Button("Reproducir", variant="primary")
    extras = gr.CheckboxGroup(extras_disponibles(), value=[], label="Superponer modelos")
    tarjetas.aviso_disponibilidad(bool(comun.aviso_despliegue_ligero()), detalle_no_disponibles())
    botones = tarjetas.botones_ejemplo(comun.EJEMPLOS)
    tarj = tarjetas.crear_tarjetas(4)
    figura = gr.Plot(label="Predicción frente a real")
    avisos = gr.Markdown()
    comparacion = gr.Dataframe(label="RMSLE del día por modelo", interactive=False)
    with gr.Accordion("Detalle del día y tabla hora por hora", open=False):
        metricas = gr.Markdown()
        tabla = gr.Dataframe(label="Hora por hora", interactive=False)
    entradas = [fecha, extras]
    salidas = [*tarj, figura, metricas, comparacion, tabla, avisos]
    boton.click(_para_ui, entradas, salidas)
    extras.change(_para_ui, entradas, salidas)
    for nombre, b in botones.items():
        b.click(lambda n=nombre: comun.EJEMPLOS[n], None, fecha).then(_para_ui, entradas, salidas)
