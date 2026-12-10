"""Pestaña 3: «Próxima semana» (modelo de evaluación, semanas del test encadenadas; S6-T7).

El usuario elige un lunes del test y ve los 7 días pronosticados en cadena frente a lo real. Cada día usa como lags las
predicciones de los días anteriores de la semana, por eso el error crece con el horizonte. La banda de referencia sale de
``reports/app/error_horizonte.csv`` (generado por ``scripts/error_horizonte.py`` con la validación, sin usar el test).
El predictor se pide por nombre a ``servicio.cargar_predictor``: cuando el ensamble se registre, aparece en el selector.
"""
import warnings
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from app import comun
from app.pestanas import tarjetas
from src import servicio

RUTA_ERROR = Path(__file__).resolve().parents[2] / "reports" / "app" / "error_horizonte.csv"
PREDICTOR_DEFECTO = "lgbm"
NOMBRES_DIA = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
AVISO_CADENA = ("**Cómo se arma la semana:** el pronóstico se emite el lunes a las 00:00. El lag de 24 h de los días 2 a 7 "
                "es **la propia predicción del modelo** del día anterior, no lo real (los lags de 168 y 336 h siguen siendo reales); por eso los errores se "
                "arrastran y el error crece con el horizonte. El clima observado hace de pronóstico (es mejor que uno real).")
AVISO_BANDA = ("La banda gris muestra, por día de horizonte, el RMSLE medio y el rango entre el percentil 10 y el 90 de las semanas de "
               "validación (hasta 2012-06-30); se calculó sin usar el test.")

# Lunes del test cuya semana completa está en el dataset (2012-07-02 a 2012-12-24)
LUNES = [d for d in pd.date_range(comun.FECHA_MIN, comun.FECHA_MAX, freq="D")
         if d.dayofweek == 0 and d + pd.Timedelta(days=6) <= comun.FECHA_MAX]
OPCIONES_LUNES = [d.strftime("%Y-%m-%d") for d in LUNES]
LUNES_DEFECTO = "2012-09-17"


@lru_cache(maxsize=1)
def cargar_error_horizonte(ruta: Path = RUTA_ERROR) -> pd.DataFrame:
    """Lee ``error_horizonte.csv`` (7 filas, horizonte 1..7). ``FileNotFoundError`` con instrucciones si falta."""
    if not Path(ruta).exists():
        raise FileNotFoundError(f"Falta {ruta}. Genérelo con `python scripts/error_horizonte.py`.")
    return pd.read_csv(ruta)


def validar_lunes(fecha) -> pd.Timestamp:
    """Exige un lunes del test con la semana completa dentro del dataset (2012-07-02 a 2012-12-24)."""
    f = comun.validar_fecha_test(fecha)
    if f.dayofweek != 0:
        raise ValueError(f"El {f.date()} es {NOMBRES_DIA[f.dayofweek]}: elija un lunes.")
    if f not in LUNES:
        raise ValueError(f"La semana que empieza el {f.date()} se sale del dataset (termina el 2012-12-31): el último lunes válido es {LUNES[-1].date()}.")
    return f


def reproducir_semana(lunes, predictor: str = PREDICTOR_DEFECTO) -> dict:
    """Pronostica los 7 días a partir de ``lunes`` con el predictor de evaluación y los compara con lo real.

    Devuelve ``horas`` (168 filas: ``prediccion`` y ``real``), ``tabla`` (7 filas por día), ``figura`` (168 h),
    ``figura_error`` (error frente al horizonte) y ``avisos``. ``ValueError`` si ``lunes`` no es un lunes válido del test.
    """
    f = validar_lunes(lunes)
    dias = [servicio.datos_dia(f + pd.Timedelta(days=k)) for k in range(7)]
    pred = servicio.cargar_predictor(predictor, "evaluacion")
    with warnings.catch_warnings(record=True) as capturadas:
        warnings.simplefilter("always")
        out = servicio.pronosticar_semana(pred, f, [d["pronostico"] for d in dias], dias[0]["historial"], [d["feriado"] for d in dias])
    real = np.concatenate([d["real"].to_numpy(dtype=float) for d in dias])
    horas = pd.DataFrame({"prediccion": out["prediccion"].to_numpy(), "real": real}, index=out.index)
    filas, avisos = [], []
    for k in range(7):
        p, r = horas["prediccion"].to_numpy()[24 * k: 24 * k + 24], real[24 * k: 24 * k + 24]
        ok = ~np.isnan(r)
        tr = float(r[ok].sum())
        filas.append({"Día": f"{k + 1}. {NOMBRES_DIA[(f + pd.Timedelta(days=k)).dayofweek]} {(f + pd.Timedelta(days=k)).strftime('%d/%m')}",
                      "Total real": round(tr), "Total predicho": round(float(p[ok].sum())),
                      "Diferencia (%)": round((float(p[ok].sum()) - tr) / tr * 100, 1) if ok.any() and tr else np.nan,
                      "RMSLE del día": round(comun.rmsle_dia(r, p), 3), "Horas con registro": int(ok.sum())})
        if ok.sum() < 24:
            avisos.append(f"El día {k + 1} ({(f + pd.Timedelta(days=k)).date()}) tiene {int(ok.sum())} de 24 horas con registro: su total real y su RMSLE usan solo esas horas.")
    tabla = pd.DataFrame(filas)
    avisos += sorted({str(w.message) for w in capturadas if issubclass(w.category, UserWarning)})
    return {"lunes": f, "horas": horas, "tabla": tabla, "figura": figura_semana(horas, f),
            "figura_error": figura_error(tabla["RMSLE del día"].to_numpy()), "avisos": avisos}


def figura_semana(horas: pd.DataFrame, lunes: pd.Timestamp) -> Figure:
    """Gráfico de las 168 h: predicción encadenada frente a lo real, con una línea vertical al inicio de cada día."""
    fig = Figure(figsize=(10, 4.2), layout="constrained")
    ax = fig.subplots()
    x = np.arange(len(horas))
    ax.plot(x, horas["real"].to_numpy(), color=comun.COLOR_REAL, linestyle="--", marker="o", markersize=2.5, linewidth=1.1, alpha=0.8, label="Real")
    ax.plot(x, horas["prediccion"].to_numpy(), color=comun.COLOR_PRED, linewidth=2, label="Predicción encadenada")
    for k in range(1, 7):
        ax.axvline(24 * k - 0.5, color="#bbbbbb", linewidth=0.8)
    ax.set_xticks([24 * k + 12 for k in range(7)], [f"{k + 1}. {NOMBRES_DIA[k][:3]}" for k in range(7)])
    ax.set_title(f"Semana del {lunes.date()} (modelo entrenado hasta 30/06/2012)")
    ax.set_xlabel("Día de la semana (horizonte)")
    ax.set_ylabel("Bicicletas por hora")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    return fig


def figura_error(rmsle_semana) -> Figure:
    """RMSLE por día de horizonte: puntos de la semana elegida sobre la banda (media y p10-p90) de la validación."""
    fig = Figure(figsize=(7, 3.8), layout="constrained")
    ax = fig.subplots()
    h = np.arange(1, 8)
    try:
        e = cargar_error_horizonte()
        ax.fill_between(e["horizonte"], e["rmsle_p10"], e["rmsle_p90"], color="#cccccc", alpha=0.6, label="Validación: p10 a p90")
        ax.plot(e["horizonte"], e["rmsle_media"], color="#555555", linewidth=2, label="Validación: media")
    except FileNotFoundError:
        pass
    ax.plot(h, rmsle_semana, color=comun.COLOR_MOD, marker="o", linewidth=2, label="Esta semana")
    ax.set_title("Error por día de horizonte")
    ax.set_xlabel("Día de horizonte (1 = lunes)")
    ax.set_ylabel("RMSLE del día")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    return fig


def texto_resumen(r: dict) -> str:
    """Resumen en Markdown: RMSLE de la semana (horas con registro) y total semanal."""
    h = r["horas"].dropna(subset=["real"])
    rm = comun.rmsle_dia(h["real"], h["prediccion"])
    tr, tp = float(h["real"].sum()), float(h["prediccion"].sum())
    return (f"- **RMSLE de la semana (168 h, horas con registro):** {rm:.3f}\n- **Total real:** {comun.miles(tr)} bicicletas\n"
            f"- **Total predicho (mismas horas):** {comun.miles(tp)} bicicletas ({(tp - tr) / tr * 100:+.1f} %)")


def cifras(r: dict) -> list:
    """Pares ``(valor, etiqueta)`` de las tarjetas de la semana (mismas cifras y redondeos que ``texto_resumen``)."""
    h = r["horas"].dropna(subset=["real"])
    rm = comun.rmsle_dia(h["real"], h["prediccion"])
    tr, tp = float(h["real"].sum()), float(h["prediccion"].sum())
    return [(f"{rm:.3f}", "RMSLE de la semana (error típico, 168 h)"), (comun.miles(tp), f"Total semanal predicho ({(tp - tr) / tr * 100:+.1f} %)"),
            (comun.miles(tr), "Total semanal real (horas con registro)")]


def _para_ui(lunes, predictor=PREDICTOR_DEFECTO):
    try:
        r = reproducir_semana(lunes, predictor)
    except ValueError as e:
        return (*tarjetas.tarjetas_vacias(3), None, None, "", pd.DataFrame(), f"**{e}**")
    return (*tarjetas.html_tarjetas(cifras(r)), r["figura"], r["figura_error"], texto_resumen(r), r["tabla"], "\n".join(f"- {a}" for a in r["avisos"]))


def construir(demo=None) -> None:
    """Arma los componentes de la pestaña dentro del ``gr.Blocks`` actual."""
    from app.pestanas import reproducir  # el detalle de modelos no disponibles es el mismo que en «Reproducir un día real»
    gr.Markdown("Elija un **lunes del test** y vea los 7 días pronosticados en cadena frente a lo que pasó.")
    with gr.Accordion("Cómo leer esta pestaña", open=False):
        gr.Markdown(AVISO_CADENA)
        gr.Markdown(comun.AVISO_FIJO)
        gr.Markdown(AVISO_BANDA)
    with gr.Row():
        lunes = gr.Dropdown(OPCIONES_LUNES, value=LUNES_DEFECTO, label="Lunes de inicio (2012-07-02 a 2012-12-24)")
        predictor = gr.Dropdown(servicio.predictores_disponibles(), value=PREDICTOR_DEFECTO, label="Modelo")
        boton = gr.Button("Pronosticar la semana", variant="primary")
    tarjetas.aviso_disponibilidad(bool(comun.aviso_despliegue_ligero()), reproducir.detalle_no_disponibles())
    tarj = tarjetas.crear_tarjetas(3)
    figura = gr.Plot(label="168 horas: predicción frente a real")
    tabla = gr.Dataframe(label="Por día", interactive=False)
    figura_err = gr.Plot(label="Cómo crece el error con el horizonte")
    avisos = gr.Markdown()
    with gr.Accordion("Resumen en texto", open=False):
        resumen = gr.Markdown()
    salidas = [*tarj, figura, figura_err, resumen, tabla, avisos]
    boton.click(_para_ui, [lunes, predictor], salidas)
