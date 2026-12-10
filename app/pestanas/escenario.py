"""Pestaña 2: «¿Y si el clima cambia?» (parte de un día real del test y cambia solo el clima)."""
import warnings

import gradio as gr
import pandas as pd

from app import comun
from app.pestanas import tarjetas
from src import servicio

BLOQUES = (("Madrugada (0-5 h)", 0, 5), ("Mañana (6-11 h)", 6, 11), ("Tarde (12-17 h)", 12, 17), ("Noche (18-23 h)", 18, 23))
OPCIONES_CLIMA = [("Como el día real", 0)] + [(f"{k} - {v}", k) for k, v in comun.NOMBRES_CLIMA.items()]
# Rango de entrenamiento (plan §7, detalles de la pestaña): columna -> (mínimo, máximo)
RANGOS = {"temp_c": (0.8, 41.0), "atemp_c": (0.0, 50.0), "hum_pct": (0.0, 100.0), "windspeed_kmh": (0.0, 57.0)}
ROTULOS = {"temp_c": "temperatura", "atemp_c": "sensación térmica", "hum_pct": "humedad", "windspeed_kmh": "viento"}
UNIDADES = {"temp_c": "°C", "atemp_c": "°C", "hum_pct": "%", "windspeed_kmh": "km/h"}
# Plantillas: (clima por bloque [0 = como el real], Δ temperatura, Δ humedad, Δ viento)
PLANTILLAS = {
    "Personalizado": None,
    "Soleado": ((1, 1, 1, 1), 0.0, -10.0, 0.0),
    "Nublado": ((2, 2, 2, 2), 0.0, 10.0, 0.0),
    "Lluvia por la tarde": ((0, 0, 3, 0), -2.0, 20.0, 5.0),
    "Tormenta": ((3, 4, 4, 4), -4.0, 30.0, 15.0),
}


def aplicar_cambios(pronostico: pd.DataFrame, bloques=(0, 0, 0, 0), d_temp=0.0, d_hum=0.0, d_viento=0.0):
    """Copia del pronóstico con el clima cambiado. Devuelve ``(nuevo, recortes)``.

    ``bloques``: ``weathersit`` por bloque horario (0 = como el día real). Los deltas se aplican a todo el día
    (``d_temp`` a ``temp_c`` y ``atemp_c``) y cada columna ajustada se recorta al rango de entrenamiento;
    ``recortes`` es la lista de avisos de los recortes que de verdad cambiaron valores.
    """
    p = pronostico.copy()
    for valor, (_, h0, h1) in zip(bloques, BLOQUES):
        if int(valor) not in (0, 1, 2, 3, 4):
            raise ValueError(f"El clima de un bloque debe ser 0 (como el real) o 1 a 4; llegó {valor!r}")
        if valor:
            p.loc[p["hr"].between(h0, h1), "weathersit"] = int(valor)
    deltas = {"temp_c": d_temp, "atemp_c": d_temp, "hum_pct": d_hum, "windspeed_kmh": d_viento}
    recortes = []
    for col, delta in deltas.items():
        if not delta:
            continue
        crudo = p[col] + delta
        lo, hi = RANGOS[col]
        p[col] = crudo.clip(lo, hi)
        n = int((crudo != p[col]).sum())
        if n:
            recortes.append(f"{ROTULOS[col]}: fuera del rango de entrenamiento ({lo:g} a {hi:g} {UNIDADES[col]}); "
                            f"se limitó en {n} horas.")
    return p, recortes


def _predecir(f, pron, d):
    with warnings.catch_warnings(record=True) as capturadas:
        warnings.simplefilter("always")
        out = servicio.cargar_predictor("lgbm", "evaluacion").predecir_dia(f, pron, d["historial"], d["feriado"])
    return out, sorted({str(w.message) for w in capturadas if issubclass(w.category, UserWarning)})


def simular(fecha, bloques=(0, 0, 0, 0), d_temp=0.0, d_hum=0.0, d_viento=0.0) -> dict:
    """Predice el día original y el modificado con el **mismo historial** (solo cambia el clima).

    Devuelve ``original`` y ``modificada`` (arrays de 24), ``delta_total``, ``delta_pct``, ``tabla`` (horas con más cambio),
    ``resumen`` (texto del ajuste), ``figura`` y ``avisos``. ``ValueError`` si la fecha no es del test.
    """
    f = comun.validar_fecha_test(fecha)
    d = servicio.datos_dia(f)
    pron2, recortes = aplicar_cambios(d["pronostico"], bloques, d_temp, d_hum, d_viento)
    o1, av1 = _predecir(f, d["pronostico"], d)
    o2, _ = _predecir(f, pron2, d)
    orig, mod = o1["prediccion"].to_numpy(), o2["prediccion"].to_numpy()
    delta = float(mod.sum() - orig.sum())
    pct = delta / orig.sum() * 100 if orig.sum() else float("nan")
    cambio = mod - orig
    top = pd.DataFrame({"Hora": o1["hr"].to_numpy(), "Original": orig.round(0), "Modificada": mod.round(0), "Cambio": cambio.round(0),
                        "Cambio (%)": (cambio / orig.clip(min=1) * 100).round(1)})
    top = top.reindex(top["Cambio"].abs().sort_values(ascending=False).index).head(6).reset_index(drop=True)
    partes = [f"{nombre.split(' (')[0].lower()}: " + (comun.NOMBRES_CLIMA[int(b)] if b else "como el día real") for (nombre, _, _), b in zip(BLOQUES, bloques)]
    resumen = (f"Ajuste aplicado: {'; '.join(partes)}. Δ temperatura {d_temp:+g} °C, Δ humedad {d_hum:+g} puntos, Δ viento {d_viento:+g} km/h.")
    series = [("Original (clima real)", orig, comun.COLOR_PRED, "linea"), ("Modificada", mod, comun.COLOR_MOD, "linea")]
    if (~d["real"].isna()).any():
        series.append(("Real (referencia)", d["real"].to_numpy(), "#bdbdbd", "tenue"))
    fig = comun.figura_curvas(o1["hr"], series, f"Efecto del clima sobre el {f.date()}")
    avisos = recortes + [a for a in av1 if a not in recortes]
    return {"original": orig, "modificada": mod, "delta_total": delta, "delta_pct": pct, "tabla": top, "resumen": resumen,
            "figura": fig, "avisos": avisos}


def _signo(r: dict) -> str:
    return "sin cambio" if not r["delta_total"] else f"{r['delta_total']:+,.0f}".replace(",", " ") + f" bicicletas ({r['delta_pct']:+.1f} %)"


def cifras(r: dict) -> list:
    """Pares ``(valor, etiqueta)`` de las tarjetas del escenario (mismas cifras y redondeos que el texto)."""
    cambio = "sin cambio" if not r["delta_total"] else f"{r['delta_total']:+,.0f}".replace(",", " ") + f" ({r['delta_pct']:+.1f} %)"
    return [(comun.miles(r["original"].sum()), "Total original (bicicletas)"), (comun.miles(r["modificada"].sum()), "Total modificado (bicicletas)"),
            (cambio, "Cambio total")]


def _para_ui(fecha, b0, b1, b2, b3, d_temp, d_hum, d_viento):
    try:
        r = simular(fecha, (b0, b1, b2, b3), d_temp, d_hum, d_viento)
    except ValueError as e:
        return (*tarjetas.tarjetas_vacias(3), None, "", pd.DataFrame(), f"**{e}**")
    texto = (f"- **Total original:** {comun.miles(r['original'].sum())} bicicletas\n- **Total modificado:** {comun.miles(r['modificada'].sum())} bicicletas\n"
             f"- **Cambio total:** {_signo(r)}\n\n{r['resumen']}")
    return (*tarjetas.html_tarjetas(cifras(r)), r["figura"], texto, r["tabla"], "\n".join(f"- {a}" for a in r["avisos"]))


def _plantilla(nombre):
    t = PLANTILLAS[nombre]
    return [gr.skip()] * 7 if t is None else [*t[0], t[1], t[2], t[3]]


def construir(demo=None) -> None:
    """Arma los componentes de la pestaña dentro del ``gr.Blocks`` actual."""
    gr.Markdown("Parta de un día real del test y cambie **solo el clima**: el historial de demanda es el mismo en las dos curvas.")
    with gr.Accordion("Cómo leer esta pestaña", open=False):
        gr.Markdown(comun.AVISO_FIJO)
        gr.Markdown("Los valores se limitan al rango de entrenamiento: temperatura 0.8 a 41 °C, sensación térmica 0 a 50 °C, "
                    "humedad 0 a 100 %, viento 0 a 57 km/h.")
    with gr.Row():
        fecha = gr.DateTime(label="Fecha (AAAA-MM-DD)", include_time=False, type="string", value=comun.EJEMPLOS["Día normal"])
        plantilla = gr.Dropdown(list(PLANTILLAS), value="Personalizado", label="Plantilla de clima")
    botones = tarjetas.botones_ejemplo(comun.EJEMPLOS)
    with gr.Row():
        bloques = [gr.Dropdown(OPCIONES_CLIMA, value=0, label=nombre) for nombre, _, _ in BLOQUES]
    with gr.Row():
        d_temp = gr.Slider(-15, 15, value=0, step=0.5, label="Δ temperatura (°C)")
        d_hum = gr.Slider(-50, 50, value=0, step=5, label="Δ humedad (puntos %)")
        d_viento = gr.Slider(-20, 30, value=0, step=1, label="Δ viento (km/h)")
    boton = gr.Button("Simular", variant="primary")
    tarj = tarjetas.crear_tarjetas(3)
    figura = gr.Plot(label="Original frente a modificada")
    avisos = gr.Markdown()
    tabla = gr.Dataframe(label="Horas con más cambio", interactive=False)
    with gr.Accordion("Resumen en texto y ajuste aplicado", open=False):
        resumen = gr.Markdown()
    entradas = [fecha, *bloques, d_temp, d_hum, d_viento]
    salidas = [*tarj, figura, resumen, tabla, avisos]
    boton.click(_para_ui, entradas, salidas)
    plantilla.change(_plantilla, plantilla, [*bloques, d_temp, d_hum, d_viento]).then(_para_ui, entradas, salidas)
    for nombre, b in botones.items():
        b.click(lambda n=nombre: comun.EJEMPLOS[n], None, fecha).then(_para_ui, entradas, salidas)
