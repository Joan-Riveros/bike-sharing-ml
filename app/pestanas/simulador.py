"""Pestaña 4: «Simulador: después del dataset» (modelo de producción; S7-T4).

Se simula que hoy es 31/12/2012 a las 23:59: el historial son los últimos 14 días reales del dataset y se pronostica 1 día
(01/01/2013) o 7 días (01/01 a 07/01/2013). El usuario ingresa por día la condición del clima, la temperatura mínima y
máxima, la humedad y el viento; ``src/clima.py`` los convierte en 24 horas con la curva diurna típica del dataset. La semana
se encadena con ``servicio.pronosticar_semana``. La banda sale de ``reports/app/error_horizonte_todos.csv`` (validación,
semanas que empiezan en cualquier día; ``scripts/error_horizonte.py --todos``) y es asimétrica (S8-T4): usa los percentiles 10 y 90 del
error firmado del total diario, ``real/predicho - 1``, por día de horizonte. Se compara con el mismo día de la semana de
2012 (52 semanas antes), que es real.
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
from src import clima, predict, servicio

RUTA_ERROR = Path(__file__).resolve().parents[2] / "reports" / "app" / "error_horizonte_todos.csv"
PREDICTOR = "lgbm"
USO = "produccion"
HOY_SIMULADO = "31/12/2012"
PRIMER_DIA = pd.Timestamp("2013-01-01")
MAX_DIAS = 7
OPCIONES_HORIZONTE = [("1 día (01/01/2013)", 1), ("7 días (01/01 a 07/01/2013)", 7)]

AVISO_FECHA = (f"**Estamos simulando que hoy es {HOY_SIMULADO} para tener datos en los cuales basarnos.** El historial son los últimos "
               "14 días reales del dataset y el clima que usted ingresa hace de pronóstico.")
AVISO_BANDA = ("**Cómo leer la banda:** va del percentil 10 al percentil 90 del error firmado del total diario (real/predicho - 1) que tuvo el modelo en "
               "validación, por día de horizonte (semanas que empiezan en cualquier día y fechas hasta 30/06/2012; no se usó el test). **No es un "
               "intervalo exacto**: el real puede salir de la banda. El modelo tiende a quedarse corto, por eso la banda sube más de lo que baja.")
AVISO_CADENA = ("Con 7 días, el lag de 24 h de los días 2 a 7 es la predicción del día anterior (no hay datos reales de 2013), por eso la banda se "
                "ensancha con el horizonte.")
AVISO_ANIO = ("El modelo de producción se entrenó con 2011 y 2012 (hasta el 31/12/2012). Para 2013 usa el nivel de 2012 como referencia, así que no "
              "captura un crecimiento posible del servicio. No hay datos reales de 2013 para verificar la predicción.")

COLUMNAS = ["Fecha", "Condición (1-4)", "Temp. mín (°C)", "Temp. máx (°C)", "Humedad (%)", "Viento (km/h)", "Feriado"]
COLUMNAS_HORAS = ["Hora", "Condición (1-4)", "Temp (°C)", "Sensación (°C)", "Humedad (%)", "Viento (km/h)"]
LEYENDA_CONDICION = " · ".join(f"{k} = {v}" for k, v in clima.NOMBRES_CLIMA.items())


# --------------------------------------------------------------------------------------------------------------------
# Datos de apoyo
# --------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def cargar_error_todos(ruta: Path = RUTA_ERROR) -> pd.DataFrame:
    """Lee ``error_horizonte_todos.csv`` (7 filas, horizonte 1..7). ``FileNotFoundError`` con instrucciones si falta."""
    if not Path(ruta).exists():
        raise FileNotFoundError(f"Falta {ruta}. Genérelo con `python scripts/error_horizonte.py --todos`.")
    return pd.read_csv(ruta)


def banda(prediccion, dia_horizonte, err: pd.DataFrame) -> tuple:
    """Banda asimétrica ``(bajo, alto)``: ``prediccion * (1 + p)`` con ``p`` = percentil 10 y 90 del error firmado ``real/predicho - 1``.

    ``err`` es ``cargar_error_todos()`` indexado por ``horizonte``. El percentil 10 se limita a ``<= 0`` y el 90 a ``>= 0`` para que
    la banda siempre contenga la predicción; ``bajo`` nunca es negativo.
    """
    p10 = dia_horizonte.map(err["err_firmado_p10"]).clip(upper=0).to_numpy()
    p90 = dia_horizonte.map(err["err_firmado_p90"]).clip(lower=0).to_numpy()
    return prediccion * (1 + p10).clip(min=0), prediccion * (1 + p90)


@lru_cache(maxsize=1)
def texto_fiestas() -> str:
    """Aviso de que los últimos 14 días reales son fiestas de fin de año, con la demanda diaria frente a la de 2012."""
    ult = servicio.ultimo_historial(14)
    anio = servicio.ultimo_historial(366)
    d14, d366 = float(ult.mean() * 24), float(anio.mean() * 24)
    return (f"**Ojo con el historial:** los últimos 14 días reales (18 al 31/12/2012) son fiestas de fin de año, con demanda baja: "
            f"{comun.miles(d14)} bicicletas por día en promedio frente a {comun.miles(d366)} en todo 2012 ({(d14 / d366 - 1) * 100:+.0f} %). "
            "El modelo usa esos días como lags, así que tiende a predecir una demanda baja en las primeras fechas de enero.")


def fecha_equivalente_2012(fecha) -> pd.Timestamp:
    """Mismo día de la semana de 2012 más cercano: 364 días (52 semanas) antes."""
    return pd.Timestamp(fecha).normalize() - pd.Timedelta(days=364)


def tabla_entrada(n: int = 1, plantilla: str = clima.PLANTILLA_DEFECTO) -> pd.DataFrame:
    """Tabla de ingreso simple con ``n`` días (desde el 01/01/2013), todos con la ``plantilla`` y el feriado oficial."""
    t = clima.PLANTILLAS[plantilla]
    filas = []
    for k in range(n):
        f = PRIMER_DIA + pd.Timedelta(days=k)
        cal = clima.calendario(f)
        filas.append([f"{f.strftime('%d/%m/%Y')} ({cal['dia_nombre']})", t["weathersit"], t["tmin"], t["tmax"], t["hum"], t["viento"], cal["feriado"]])
    return pd.DataFrame(filas, columns=COLUMNAS)


def _numero(v, nombre: str, dia: int) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"Día {dia}: {nombre} no es un número ({v!r}).") from None
    if np.isnan(x):
        raise ValueError(f"Día {dia}: falta {nombre}.")
    return x


def leer_entradas(tabla) -> list:
    """Convierte la tabla de ingreso en una lista de diccionarios (uno por día) y la valida. ``ValueError`` si algo no cuadra."""
    if tabla is None or len(tabla) == 0:
        raise ValueError("La tabla de ingreso está vacía.")
    if len(tabla) > MAX_DIAS:
        raise ValueError(f"Se pueden simular de 1 a {MAX_DIAS} días; llegaron {len(tabla)}.")
    t = pd.DataFrame(tabla).reset_index(drop=True)
    if t.shape[1] < len(COLUMNAS):
        raise ValueError("A la tabla de ingreso le faltan columnas.")
    out = []
    for k in range(len(t)):
        fila = t.iloc[k]
        w = _numero(fila.iloc[1], "la condición", k + 1)
        d = {"weathersit": int(w) if w == int(w) else w, "tmin": _numero(fila.iloc[2], "la temperatura mínima", k + 1),
             "tmax": _numero(fila.iloc[3], "la temperatura máxima", k + 1), "hum": _numero(fila.iloc[4], "la humedad", k + 1),
             "viento": _numero(fila.iloc[5], "el viento", k + 1), "feriado": bool(fila.iloc[6]) if not pd.isna(fila.iloc[6]) else False}
        try:
            clima.validar_ingreso(d["weathersit"], d["tmin"], d["tmax"], d["hum"], d["viento"])
        except ValueError as e:
            raise ValueError(f"Día {k + 1}: {e}") from None
        out.append(d)
    return out


def horas_a_pronostico(tabla_horas) -> pd.DataFrame:
    """Convierte la tabla avanzada de 24 filas en el esquema de ``predict.py`` y lo valida (``ValueError`` si no es válida)."""
    t = pd.DataFrame(tabla_horas)
    if len(t) != 24 or t.shape[1] < 6:
        raise ValueError("La tabla avanzada debe tener 24 filas (una por hora) y 6 columnas.")
    try:
        p = pd.DataFrame({"hr": range(24), "weathersit": pd.to_numeric(t.iloc[:, 1]).round().astype(int).to_numpy(),
                          "temp_c": pd.to_numeric(t.iloc[:, 2]).to_numpy(), "atemp_c": pd.to_numeric(t.iloc[:, 3]).to_numpy(),
                          "hum_pct": pd.to_numeric(t.iloc[:, 4]).to_numpy(), "windspeed_kmh": pd.to_numeric(t.iloc[:, 5]).to_numpy()})
    except (TypeError, ValueError):
        raise ValueError("La tabla avanzada tiene valores que no son números.") from None
    return predict.validar_pronostico(p)


def tabla_horas_desde(entrada: dict, fecha) -> pd.DataFrame:
    """Las 24 horas que genera ``clima.dia_a_horas`` para un día, en el formato editable del modo avanzado."""
    h = clima.dia_a_horas(fecha, entrada["weathersit"], entrada["tmin"], entrada["tmax"], entrada["hum"], entrada["viento"])
    return pd.DataFrame({COLUMNAS_HORAS[0]: h["hr"], COLUMNAS_HORAS[1]: h["weathersit"], COLUMNAS_HORAS[2]: h["temp_c"].round(1),
                         COLUMNAS_HORAS[3]: h["atemp_c"].round(1), COLUMNAS_HORAS[4]: h["hum_pct"].round(0), COLUMNAS_HORAS[5]: h["windspeed_kmh"].round(1)})


# --------------------------------------------------------------------------------------------------------------------
# Simulación
# --------------------------------------------------------------------------------------------------------------------
def simular(entradas: list, horas_avanzadas=None, dia_avanzado: int = 0, predictor: str = PREDICTOR) -> dict:
    """Pronostica ``len(entradas)`` días desde el 01/01/2013 con el modelo de producción.

    ``entradas``: lista de diccionarios de ``leer_entradas`` (``weathersit``, ``tmin``, ``tmax``, ``hum``, ``viento``, ``feriado``).
    ``horas_avanzadas`` y ``dia_avanzado`` (1..n): reemplazan las 24 horas de ese día por la tabla avanzada.
    Devuelve ``horas`` (24 n filas: ``prediccion``, ``bajo``, ``alto``, ``dia_horizonte``, ``real_2012``), ``tabla`` (una fila por día),
    ``figura``, ``resumen`` (Markdown) y ``avisos``.
    """
    n = len(entradas)
    if not 1 <= n <= MAX_DIAS:
        raise ValueError(f"Se pueden simular de 1 a {MAX_DIAS} días; llegaron {n}.")
    if dia_avanzado and not 1 <= dia_avanzado <= n:
        raise ValueError(f"El día {dia_avanzado} de la tabla avanzada está fuera del horizonte elegido ({n} día(s)).")
    err = cargar_error_todos().set_index("horizonte")
    cals = [clima.calendario(PRIMER_DIA + pd.Timedelta(days=k), e["feriado"]) for k, e in enumerate(entradas)]
    pron, avisos = [], []
    for k, e in enumerate(entradas):
        if dia_avanzado == k + 1 and horas_avanzadas is not None:
            pron.append(horas_a_pronostico(horas_avanzadas))
            avisos.append(f"El día {k + 1} usa la tabla avanzada de 24 horas en lugar del ingreso simple.")
        else:
            pron.append(clima.dia_a_horas(cals[k]["fecha"], e["weathersit"], e["tmin"], e["tmax"], e["hum"], e["viento"]))
            fuera = clima.avisos_extrapolacion(e["tmin"], e["tmax"], e["hum"], e["viento"])
            if fuera:
                avisos.append(f"Día {k + 1}: " + "; ".join(fuera) + ". El modelo extrapola y la predicción es menos confiable.")
    pred = servicio.cargar_predictor(predictor, USO)
    with warnings.catch_warnings(record=True) as capturadas:
        warnings.simplefilter("always")
        out = servicio.pronosticar_semana(pred, PRIMER_DIA, pron, servicio.ultimo_historial(14), [c["feriado"] for c in cals])
    avisos += sorted({str(w.message) for w in capturadas if issubclass(w.category, UserWarning) and "yr = 1" not in str(w.message)})
    horas = out[["prediccion", "dia_horizonte"]].copy()
    horas["bajo"], horas["alto"] = banda(horas["prediccion"], horas["dia_horizonte"], err)
    equiv = [fecha_equivalente_2012(PRIMER_DIA + pd.Timedelta(days=k)) for k in range(n)]
    reales = [servicio.datos_dia(f)["real"] for f in equiv]
    horas["real_2012"] = np.concatenate([r.to_numpy(dtype=float) for r in reales])
    filas = []
    for k in range(n):
        h = horas[horas["dia_horizonte"] == k + 1]
        tp, tr = float(h["prediccion"].sum()), float(np.nansum(reales[k].to_numpy(dtype=float)))
        f, c, e = PRIMER_DIA + pd.Timedelta(days=k), cals[k], entradas[k]
        filas.append({"Día": k + 1, "Fecha": f"{f.strftime('%d/%m/%Y')} ({c['dia_nombre']})",
                      "Feriado": c["nombre_feriado"] if c["feriado"] else "no",
                      "Clima": clima.resumen_clima(e["weathersit"], e["tmin"], e["tmax"], e["hum"], e["viento"]) + (" (tabla avanzada)" if dia_avanzado == k + 1 and horas_avanzadas is not None else ""),
                      "Total predicho": round(tp), "Banda baja": round(float(h["bajo"].sum())), "Banda alta": round(float(h["alto"].sum())),
                      "Mismo día de 2012": f"{equiv[k].strftime('%d/%m/%Y')} ({clima.NOMBRES_DIA[equiv[k].dayofweek]})", "Total real 2012": round(tr),
                      "Diferencia con 2012 (%)": round((tp - tr) / tr * 100, 1) if tr else np.nan})
    tabla = pd.DataFrame(filas)
    total = float(horas["prediccion"].sum())
    resumen = (f"- **Total predicho ({n} día{'s' if n > 1 else ''}):** {comun.miles(total)} bicicletas "
               f"(banda p10-p90: {comun.miles(horas['bajo'].sum())} a {comun.miles(horas['alto'].sum())})\n"
               f"- **Mismos días de 2012 (real):** {comun.miles(tabla['Total real 2012'].sum())} bicicletas")
    return {"horas": horas, "tabla": tabla, "figura": figura_simulacion(horas, n), "resumen": resumen, "avisos": avisos}


def figura_simulacion(horas: pd.DataFrame, n: int) -> Figure:
    """Curva horaria predicha con la banda de error (p10 a p90 de validación) y, de referencia, el real del mismo día de la semana de 2012."""
    fig = Figure(figsize=(10, 4.4), layout="constrained")
    ax = fig.subplots()
    x = np.arange(len(horas))
    ax.fill_between(x, horas["bajo"].to_numpy(), horas["alto"].to_numpy(), color="#cfe0f3", alpha=0.8, label="Banda: percentiles 10 a 90 del error en validación")
    ax.plot(x, horas["real_2012"].to_numpy(), color=comun.COLOR_REAL, linestyle="--", marker="o", markersize=2.5, linewidth=1.1, alpha=0.8,
            label="Mismo día de la semana de 2012 (real)")
    ax.plot(x, horas["prediccion"].to_numpy(), color=comun.COLOR_PRED, linewidth=2.2, label="Predicción (modelo de producción)")
    if n == 1:
        ax.set_xticks(range(0, 24, 2))
        ax.set_xlabel("Hora del día (01/01/2013)")
    else:
        for k in range(1, n):
            ax.axvline(24 * k - 0.5, color="#bbbbbb", linewidth=0.8)
        ax.set_xticks([24 * k + 12 for k in range(n)], [(PRIMER_DIA + pd.Timedelta(days=k)).strftime("%d/%m") for k in range(n)])
        ax.set_xlabel("Día (enero de 2013)")
    ax.set_title("Demanda simulada después del dataset")
    ax.set_ylabel("Bicicletas por hora")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    return fig


# --------------------------------------------------------------------------------------------------------------------
# Interfaz
# --------------------------------------------------------------------------------------------------------------------
def _cambiar_horizonte(horizonte, tabla):
    """Ajusta la tabla de ingreso al horizonte: recorta o agrega días (los nuevos copian el último ingreso)."""
    n = int(horizonte)
    t = pd.DataFrame(tabla).reset_index(drop=True) if tabla is not None and len(tabla) else tabla_entrada(1)
    base = tabla_entrada(n)
    for k in range(min(n, len(t))):
        base.iloc[k, 1:6] = t.iloc[k, 1:6].to_numpy()
        base.iloc[k, 6] = bool(t.iloc[k, 6])
    for k in range(len(t), n):
        base.iloc[k, 1:6] = t.iloc[len(t) - 1, 1:6].to_numpy() if len(t) else base.iloc[k, 1:6]
    return base, gr.Dropdown(choices=list(range(1, n + 1)), value=1)


def _aplicar_plantilla(plantilla, horizonte):
    return tabla_entrada(int(horizonte), plantilla)


def _cargar_avanzado(tabla, dia):
    try:
        entradas = leer_entradas(tabla)
        if not 1 <= int(dia) <= len(entradas):
            raise ValueError(f"El día {dia} no está en el horizonte elegido.")
        return tabla_horas_desde(entradas[int(dia) - 1], PRIMER_DIA + pd.Timedelta(days=int(dia) - 1)), ""
    except ValueError as e:
        return gr.skip(), f"**{e}**"


def cifras(r: dict) -> list:
    """Pares ``(valor, etiqueta)`` de las tarjetas del simulador (mismas cifras y redondeos que ``r['resumen']``)."""
    h, n = r["horas"], len(r["tabla"])
    return [(comun.miles(h["prediccion"].sum()), f"Total predicho ({n} día{'s' if n > 1 else ''}, bicicletas)"),
            (f"{comun.miles(h['bajo'].sum())} a {comun.miles(h['alto'].sum())}", "Banda p10-p90 del total"),
            (comun.miles(r["tabla"]["Total real 2012"].sum()), "Mismos días de 2012 (real)")]


def _para_ui(tabla, usar_avanzado, dia_avanzado, tabla_horas):
    try:
        r = simular(leer_entradas(tabla), tabla_horas if usar_avanzado else None, int(dia_avanzado) if usar_avanzado else 0)
    except ValueError as e:
        return (*tarjetas.tarjetas_vacias(3), None, "", pd.DataFrame(), f"**{e}**")
    avisos = r["avisos"] + [AVISO_ANIO] + ([AVISO_CADENA] if len(r["tabla"]) > 1 else [])
    return (*tarjetas.html_tarjetas(cifras(r)), r["figura"], r["resumen"], r["tabla"], "\n".join(f"- {a}" for a in avisos))


def construir(demo=None) -> None:
    """Arma los componentes de la pestaña dentro del ``gr.Blocks`` actual."""
    gr.Markdown(AVISO_FECHA)
    with gr.Accordion("Cómo leer esta pestaña", open=False):
        gr.Markdown(texto_fiestas())
        gr.Markdown("**Antes de interpretar:** la demanda es el total de la ciudad (no por estación); el modelo es el de **producción** (entrenado hasta el 31/12/2012) y el clima ingresado hace de pronóstico.")
        gr.Markdown(AVISO_BANDA)
    gr.Markdown(f"Ingrese el clima de cada día (condición: {LEYENDA_CONDICION}). La temperatura mínima y máxima, la humedad y el viento son del día; "
                "la forma horaria sale de la curva típica del dataset para la estación.")
    with gr.Row():
        horizonte = gr.Radio(OPCIONES_HORIZONTE, value=1, label="Horizonte")
        plantilla = gr.Dropdown(list(clima.PLANTILLAS), value=clima.PLANTILLA_DEFECTO, label="Plantilla de clima")
        aplicar = gr.Button("Aplicar la plantilla a todos los días", size="sm")
    tabla = gr.Dataframe(tabla_entrada(1), headers=COLUMNAS, datatype=["str", "number", "number", "number", "number", "number", "bool"],
                         interactive=True, static_columns=[0], label="Clima por día (editable)")
    with gr.Accordion("Modo avanzado: 24 horas de un día", open=False):
        gr.Markdown("Cargue las 24 horas que se generan para un día, edítelas hora por hora y marque la casilla para usarlas en lugar del ingreso simple.")
        with gr.Row():
            dia_av = gr.Dropdown(list(range(1, 2)), value=1, label="Día")
            cargar = gr.Button("Cargar las 24 horas de ese día", size="sm")
            usar_av = gr.Checkbox(False, label="Usar la tabla de 24 horas en la simulación")
        tabla_av = gr.Dataframe(tabla_horas_desde(leer_entradas(tabla_entrada(1))[0], PRIMER_DIA), headers=COLUMNAS_HORAS, datatype="number",
                                interactive=True, static_columns=[0], label="24 horas del día elegido")
        msg_av = gr.Markdown()
    boton = gr.Button("Simular", variant="primary")
    tarj = tarjetas.crear_tarjetas(3)
    figura = gr.Plot(label="Curva horaria predicha")
    tabla_res = gr.Dataframe(label="Por día", interactive=False)
    avisos = gr.Markdown()
    with gr.Accordion("Resumen en texto", open=False):
        resumen = gr.Markdown()
    salidas = [*tarj, figura, resumen, tabla_res, avisos]
    entradas = [tabla, usar_av, dia_av, tabla_av]
    boton.click(_para_ui, entradas, salidas)
    aplicar.click(_aplicar_plantilla, [plantilla, horizonte], tabla)
    horizonte.change(_cambiar_horizonte, [horizonte, tabla], [tabla, dia_av])
    cargar.click(_cargar_avanzado, [tabla, dia_av], [tabla_av, msg_av])
