"""Pestaña 6: «Monitoreo» (simulación diaria del test con el modelo de evaluación; salidas precalculadas de S7-T3).

Solo lee los CSV de ``reports/monitoreo/`` (generados por ``notebooks/15_monitoreo.ipynb``): no carga modelos ni simula nada en vivo.
"""
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from matplotlib.figure import Figure

from app import comun
from app.pestanas import tarjetas

DIR_MONITOREO = Path(__file__).resolve().parents[2] / "reports" / "monitoreo"
ARCHIVOS = ("diario", "alarmas", "politica_mensual", "umbrales")
REGLAS = {"Reglas iniciales (plan)": "inicial", "Reglas propuestas (calibradas)": "propuesta"}
SANDY = (pd.Timestamp("2012-10-29"), pd.Timestamp("2012-10-30"))
ROJO = "#c0392b"
NOMBRES_TIPO = {"error_rmsle": "Error (RMSLE diario)", "psi_demanda": "PSI de la demanda",
                "psi_lag_24": "PSI de lag_24", "psi_demanda_mensual": "PSI de la demanda (ref. mensual)"}
AVISO_BREVE = "Simulación, no operación real: se reprodujo el test día por día con el modelo de evaluación."
AVISO = ("**Simulación, no operación real.** Se reprodujo el test (2012-07-01 a 2012-12-31) día por día con el modelo de evaluación "
         "(entrenado hasta el 30/06/2012), como si estuviera en servicio. El test se usó solo para simular; no eligió ningún modelo ni parámetro. "
         "Los resultados vienen precalculados del notebook 15.")


@lru_cache(maxsize=1)
def cargar(directorio: Path = DIR_MONITOREO) -> dict:
    """Lee ``diario``, ``alarmas``, ``politica_mensual`` y ``umbrales`` de ``directorio``.

    Las fechas quedan como ``Timestamp``. ``FileNotFoundError`` (con instrucciones) si falta algún archivo.
    """
    faltan = [f"{n}.csv" for n in ARCHIVOS if not (directorio / f"{n}.csv").exists()]
    if faltan:
        raise FileNotFoundError(f"Faltan {faltan} en {directorio}. Se generan ejecutando notebooks/15_monitoreo.ipynb.")
    datos = {n: pd.read_csv(directorio / f"{n}.csv") for n in ARCHIVOS}
    datos["diario"]["fecha"] = pd.to_datetime(datos["diario"]["fecha"])
    for c in ("inicio", "fin", "dia_alarma"):
        datos["alarmas"][c] = pd.to_datetime(datos["alarmas"][c])
    return datos


def umbrales(datos: dict, regla: str) -> dict:
    """Umbrales y duraciones de la regla (``inicial`` o ``propuesta``) como diccionario."""
    fila = datos["umbrales"].set_index("regla").loc[regla]
    return {k: float(v) for k, v in fila.items()}


def eventos_regla(datos: dict, regla: str) -> pd.DataFrame:
    """Eventos de alarma de la regla elegida, ordenados por fecha de inicio."""
    if regla not in REGLAS.values():
        raise ValueError(f"Regla desconocida: {regla!r}. Opciones: {sorted(REGLAS.values())}")
    return datos["alarmas"].query("regla == @regla").sort_values(["inicio", "tipo"]).reset_index(drop=True)


def _marcar(ax, eventos: pd.DataFrame, tipos: tuple, color: str) -> None:
    """Sombrea los períodos de alarma de los ``tipos`` dados y marca Sandy."""
    for _, e in eventos[eventos["tipo"].isin(tipos)].iterrows():
        ax.axvspan(e["inicio"] - pd.Timedelta(hours=12), e["fin"] + pd.Timedelta(hours=12), color=color, alpha=0.15)
    ax.axvspan(SANDY[0] - pd.Timedelta(hours=12), SANDY[1] + pd.Timedelta(hours=12), color="#d95f02", alpha=0.3)


def figura_rmsle(diario: pd.DataFrame, eventos: pd.DataFrame, umbral: float) -> Figure:
    """RMSLE diario con el umbral, los días que lo superan, los períodos de alarma de error (sombra roja) y Sandy."""
    fig = Figure(figsize=(10, 4.2), layout="constrained")
    ax = fig.subplots()
    ax.plot(diario["fecha"], diario["rmsle"], color=comun.COLOR_PRED, linewidth=1.3, marker="o", markersize=2.5, label="RMSLE diario")
    ax.axhline(umbral, color=ROJO, linestyle="--", linewidth=1.2, label=f"umbral {umbral:g}")
    sobre = diario[diario["rmsle"] > umbral]
    ax.scatter(sobre["fecha"], sobre["rmsle"], color=ROJO, s=20, zorder=3, label=f"días sobre el umbral ({len(sobre)})")
    _marcar(ax, eventos, ("error_rmsle",), ROJO)
    ax.text(SANDY[0], ax.get_ylim()[1] * 0.97, "Sandy", color="#d95f02", fontsize=8, va="top")
    ax.set_ylabel("RMSLE del día")
    ax.set_title("RMSLE diario (sombra roja: alarma de error)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    return fig


def figura_psi(diario: pd.DataFrame, eventos: pd.DataFrame, umbral: float) -> Figure:
    """PSI de la demanda y de ``lag_24`` con el umbral y los períodos de alarma de PSI (sombra azul)."""
    fig = Figure(figsize=(10, 4.2), layout="constrained")
    ax = fig.subplots()
    ax.plot(diario["fecha"], diario["psi_demanda"], color=comun.COLOR_PRED, linewidth=1.6, label="PSI de la demanda (14 días frente a train)")
    ax.plot(diario["fecha"], diario["psi_lag_24"], color=comun.COLOR_REAL, linewidth=1.0, linestyle=":", label="PSI de lag_24")
    ax.axhline(umbral, color=ROJO, linestyle="--", linewidth=1.2, label=f"umbral {umbral:g}")
    _marcar(ax, eventos, ("psi_demanda", "psi_lag_24"), comun.COLOR_PRED)
    ax.set_ylabel("PSI")
    ax.set_title("PSI de la demanda y de lag_24 (sombra azul: alarma de PSI)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    return fig


def figura_politica(politica: pd.DataFrame) -> Figure:
    """Barras del RMSLE por mes con y sin reentrenamiento mensual (sin la fila global)."""
    meses = politica[politica["mes"] != "global"]
    x = range(len(meses))
    w = 0.38
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    ax.bar([i - w / 2 for i in x], meses["rmsle_sin"], w, color=comun.COLOR_REAL, label="sin reentrenar")
    ax.bar([i + w / 2 for i in x], meses["rmsle_con"], w, color=comun.COLOR_PRED, label="reentrenando el día 1")
    for i, (a, b) in enumerate(zip(meses["rmsle_sin"], meses["rmsle_con"])):
        ax.text(i - w / 2, a, f"{a:.3f}", ha="center", va="bottom", fontsize=7)
        ax.text(i + w / 2, b, f"{b:.3f}", ha="center", va="bottom", fontsize=7)
    g = politica[politica["mes"] == "global"].iloc[0]
    ax.set_xticks(list(x))
    ax.set_xticklabels(meses["mes"])
    ax.set_ylabel("RMSLE del mes")
    ax.set_title(f"Política mensual: global {g['rmsle_sin']:.4f} a {g['rmsle_con']:.4f} ({g['mejora_pct']:.1f} %)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3, axis="y")
    return fig


def tabla_eventos(eventos: pd.DataFrame) -> pd.DataFrame:
    """Tabla de eventos legible: tipo, inicio, fin, días, día en que se habría disparado y valor máximo."""
    t = pd.DataFrame({"Tipo": eventos["tipo"].map(NOMBRES_TIPO).fillna(eventos["tipo"]),
                      "Inicio": eventos["inicio"].dt.strftime("%Y-%m-%d"), "Fin": eventos["fin"].dt.strftime("%Y-%m-%d"),
                      "Días": eventos["dias"], "Día de la alarma": eventos["dia_alarma"].dt.strftime("%Y-%m-%d"),
                      "Valor máximo": eventos["valor_max"].round(3)})
    return t.reset_index(drop=True)


def tabla_politica(politica: pd.DataFrame) -> pd.DataFrame:
    """Tabla del RMSLE por mes con y sin reentrenar y la mejora porcentual."""
    return pd.DataFrame({"Mes": politica["mes"], "Horas": politica["filas"], "RMSLE sin reentrenar": politica["rmsle_sin"].round(4),
                         "RMSLE reentrenando": politica["rmsle_con"].round(4), "Mejora (%)": politica["mejora_pct"].round(1)})


def rmsle_global(d: pd.DataFrame) -> float:
    """RMSLE global del replay: media cuadrática de los RMSLE diarios ponderada por las horas con registro."""
    return float(((d["rmsle"] ** 2 * d["horas_registro"]).sum() / d["horas_registro"].sum()) ** 0.5)


def cifras(datos: dict, regla: str) -> list:
    """Pares ``(valor, etiqueta)`` de las tarjetas: RMSLE global, eventos de alarma de error y de PSI, y si Sandy dispara la de error."""
    d, ev, u = datos["diario"], eventos_regla(datos, regla), umbrales(datos, regla)
    sandy_error = ev[(ev["tipo"] == "error_rmsle") & (ev["fin"] >= SANDY[0]) & (ev["inicio"] <= SANDY[1])]
    return [(f"{rmsle_global(d):.4f}", f"RMSLE global del replay ({len(d)} días)"),
            (str(int((ev["tipo"] == "error_rmsle").sum())), "Alarmas de error (eventos)"),
            (str(int(ev["tipo"].str.startswith("psi").sum())), "Alarmas de PSI (eventos)"),
            ("sí" if len(sandy_error) else "no", "Sandy dispara la alarma de error")]


def tarjetas_vista(regla_texto: str) -> list:
    """HTML de las tarjetas para la regla elegida (texto del selector o clave interna)."""
    regla = REGLAS[regla_texto] if regla_texto in REGLAS else regla_texto
    return tarjetas.html_tarjetas(cifras(cargar(), regla))


def texto_resumen(datos: dict, regla: str) -> str:
    """Resumen en Markdown: RMSLE global, días con alarma por tipo y qué pasó con Sandy."""
    d, ev, u = datos["diario"], eventos_regla(datos, regla), umbrales(datos, regla)
    global_ = rmsle_global(d)
    por_tipo = ev.groupby("tipo")["dias"].sum().to_dict()
    lineas = [f"- **RMSLE global del replay:** {global_:.4f} ({len(d)} días; mediana diaria {d['rmsle'].median():.3f})",
              f"- **Regla de error:** RMSLE diario > {u['umbral_rmsle']:g} durante {int(u['dias_rmsle'])} días seguidos. "
              f"**Regla de PSI:** PSI > {u['umbral_psi']:g} durante {int(u['dias_psi'])} días seguidos."]
    for tipo, nombre in NOMBRES_TIPO.items():
        if tipo in por_tipo or tipo in ("error_rmsle", "psi_demanda"):
            lineas.append(f"- {nombre}: {int((ev['tipo'] == tipo).sum())} eventos, {int(por_tipo.get(tipo, 0))} días en alarma")
    sandy_error = ev[(ev["tipo"] == "error_rmsle") & (ev["fin"] >= SANDY[0]) & (ev["inicio"] <= SANDY[1])]
    sandy_dias = d[d["fecha"].isin(SANDY) & (d["rmsle"] > u["umbral_rmsle"])]
    lineas.append(f"- **Sandy (29-30/10):** {'dispara' if len(sandy_error) else 'no dispara'} la alarma de error "
                  f"({len(sandy_dias)} de los 2 días superan el umbral; la regla exige {int(u['dias_rmsle'])} seguidos).")
    return "\n".join(lineas)


def vista(regla_texto: str) -> tuple:
    """Todo lo que muestra la pestaña para la regla elegida: ``(fig_rmsle, fig_psi, resumen, tabla_eventos)``."""
    datos = cargar()
    regla = REGLAS[regla_texto] if regla_texto in REGLAS else regla_texto
    ev, u = eventos_regla(datos, regla), umbrales(datos, regla)
    return (figura_rmsle(datos["diario"], ev, u["umbral_rmsle"]), figura_psi(datos["diario"], ev, u["umbral_psi"]),
            texto_resumen(datos, regla), tabla_eventos(ev))


def construir(demo=None) -> None:
    """Arma los componentes de la pestaña dentro del ``gr.Blocks`` actual."""
    gr.Markdown(AVISO_BREVE, elem_classes=["aviso-discreto"])
    try:
        datos = cargar()
    except FileNotFoundError as e:
        gr.Markdown(f"**{e}**")
        return
    with gr.Accordion("Cómo leer esta pestaña", open=False):
        gr.Markdown(AVISO)
    regla = gr.Radio(list(REGLAS), value=list(REGLAS)[0], label="Reglas de alarma")
    tarj = tarjetas.crear_tarjetas(4, tarjetas_vista(list(REGLAS)[0]))
    f_rmsle, f_psi, resumen, eventos = vista(list(REGLAS)[0])
    fig_rmsle = gr.Plot(f_rmsle, label="RMSLE diario")
    fig_psi = gr.Plot(f_psi, label="PSI")
    gr.Markdown("**Eventos de alarma**")
    tabla = gr.Dataframe(eventos, interactive=False)
    with gr.Accordion("Resumen en texto y reglas", open=False):
        resumen_md = gr.Markdown(resumen)
    regla.change(vista, regla, [fig_rmsle, fig_psi, resumen_md, tabla])
    regla.change(tarjetas_vista, regla, tarj)
    gr.Markdown("### Reentrenamiento mensual (ago-dic 2012)\nEl primer día de cada mes se reentrena con todo lo anterior y se predice ese mes; "
                "se compara con el modelo sin reentrenar. Julio usa el mismo modelo en ambos casos.")
    gr.Plot(figura_politica(datos["politica_mensual"]), label="RMSLE por mes")
    gr.Dataframe(tabla_politica(datos["politica_mensual"]), interactive=False)
    gr.Markdown("El PSI frente a train es alto casi todo el verano por estacionalidad y crecimiento, no por fallas del modelo: por eso el notebook "
                "propone usarlo solo como indicador informativo (ver ficha 33).")
