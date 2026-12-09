"""Pestaña 5: «Días parecidos» (explorador descriptivo; S7-T2).

Solo lee ``reports/app/dias.csv`` (generado por ``scripts/generar_tabla_dias.py``): no carga modelos ni predice. Aquí sí se
muestran ``casual`` y ``registered`` (porcentaje casual) porque es un explorador descriptivo; nunca son entradas de un modelo (plan §2.2).
El modo «parecidos en condiciones» depende de S7-T1 y queda deshabilitado hasta entonces.
"""
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from app import comun

RUTA_DIAS = Path(__file__).resolve().parents[2] / "reports" / "app" / "dias.csv"
COLS_HORA = [f"h{h:02d}" for h in range(24)]
TODOS = "Todos"
MODO_DEMANDA = "Parecidos en demanda"
MODO_CONDICIONES = "Parecidos en condiciones (próximamente)"
POCAS_HORAS = 20      # menos horas con registro que esto: el día se marca
MIN_HORAS_COMUN = 12  # horas con registro en ambos días para poder comparar curvas
N_PARECIDOS = 5
N_RANKING = 10
FECHA_MIN, FECHA_MAX = pd.Timestamp("2011-01-01"), pd.Timestamp("2012-12-31")
NOMBRES_MES = {1: "enero", 2: "febrero", 3: "marzo", 4: "abril", 5: "mayo", 6: "junio", 7: "julio", 8: "agosto",
               9: "septiembre", 10: "octubre", 11: "noviembre", 12: "diciembre"}
METRICA = ("**Métrica de parecido:** distancia euclidiana entre las curvas de 24 h de bicicletas por hora en escala `log1p`, "
           f"usando solo las horas con registro en ambos días (mínimo {MIN_HORAS_COMUN}); el propio día se excluye.")
AVISO_DATASET = ("Solo hay 21 feriados en todo el dataset (2011-2012): los resultados con el filtro «feriado» se apoyan en muy pocos días. "
                 "Los días con menos de 20 horas registradas se marcan, porque sus totales y curvas están incompletos "
                 "(por ejemplo el 2012-10-29, huracán Sandy, con 1 hora).")
AVISO_CONDICIONES = ("**Parecidos en condiciones: disponible próximamente.** Dependerá de la tarea S7-T1 (vecinos por clima y calendario, "
                     "sin mirar la demanda); todavía no existe. Mientras tanto se muestra «parecidos en demanda».")


@lru_cache(maxsize=1)
def cargar(ruta: Path = RUTA_DIAS) -> pd.DataFrame:
    """Lee ``dias.csv`` (una fila por día) con ``fecha`` como ``Timestamp``. ``FileNotFoundError`` con instrucciones si falta."""
    if not Path(ruta).exists():
        raise FileNotFoundError(f"Falta {ruta}. Genérelo con `python scripts/generar_tabla_dias.py`.")
    return pd.read_csv(ruta, parse_dates=["fecha"])


def _elige(valor) -> bool:
    return valor is not None and valor != TODOS and valor != ""


def filtrar(df: pd.DataFrame, tipo=None, estacion=None, mes=None, anio=None, clima=None, temp_min=None, temp_max=None) -> pd.DataFrame:
    """Días de ``df`` que cumplen todos los filtros dados (``None`` o «Todos» = sin filtro).

    ``tipo``: laboral / fin de semana / feriado; ``estacion``: invierno, primavera, verano, otoño; ``mes``: 1-12;
    ``anio``: 2011 o 2012; ``clima``: 1-4 (predominante); ``temp_min``/``temp_max``: rango de temperatura media en °C (inclusive).
    """
    m = pd.Series(True, index=df.index)
    if _elige(tipo):
        m &= df["tipo_dia"] == tipo
    if _elige(estacion):
        m &= df["estacion"] == estacion
    if _elige(mes):
        m &= df["mes"] == int(mes)
    if _elige(anio):
        m &= df["anio"] == int(anio)
    if _elige(clima):
        m &= df["clima"] == int(clima)
    if temp_min is not None:
        m &= df["temp_media"] >= temp_min
    if temp_max is not None:
        m &= df["temp_media"] <= temp_max
    return df[m]


def ranking(df: pd.DataFrame, n: int = N_RANKING, mas: bool = True) -> pd.DataFrame:
    """Los ``n`` días con más (``mas=True``) o menos bicicletas totales de ``df``, ordenados."""
    return df.sort_values(["total", "fecha"], ascending=[not mas, True]).head(n)


def distancias(df: pd.DataFrame, fecha) -> pd.DataFrame:
    """Distancia de la curva de ``fecha`` a la de cada día de ``df`` (sin incluir ``fecha``), de menor a mayor.

    Euclidiana sobre ``log1p`` de la curva de 24 h, solo en las horas con registro en ambos días; se descartan los días con menos
    de ``MIN_HORAS_COMUN`` horas en común. Devuelve ``fecha``, ``distancia`` y ``horas_comunes``. ``KeyError`` si ``fecha`` no está en la tabla.
    """
    f = pd.Timestamp(fecha).normalize()
    ref = cargar()
    fila = ref[ref["fecha"] == f]
    if fila.empty:
        raise KeyError(f"{f.date()} no está en el dataset (2011-01-01 a 2012-12-31).")
    c_ref = np.log1p(fila[COLS_HORA].to_numpy(float)[0])
    cand = df[df["fecha"] != f]
    c = np.log1p(cand[COLS_HORA].to_numpy(float))
    ok = ~np.isnan(c) & ~np.isnan(c_ref)
    n = ok.sum(axis=1)
    d = np.sqrt(np.where(ok, (c - c_ref) ** 2, 0.0).sum(axis=1))
    out = pd.DataFrame({"fecha": cand["fecha"].to_numpy(), "distancia": d, "horas_comunes": n})
    return out[out["horas_comunes"] >= MIN_HORAS_COMUN].sort_values(["distancia", "fecha"]).reset_index(drop=True)


def parecidos(df: pd.DataFrame, fecha, k: int = N_PARECIDOS) -> pd.DataFrame:
    """Los ``k`` días de ``df`` más parecidos en demanda a ``fecha``: columnas de ``dias.csv`` más ``distancia`` y ``horas_comunes``."""
    d = distancias(df, fecha).head(k)
    return d.merge(cargar(), on="fecha", how="left")


def marca(horas: int) -> str:
    """Texto de aviso si el día tiene pocas horas registradas."""
    return f"solo {int(horas)} h registradas" if horas < POCAS_HORAS else ""


def _fila_texto(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"Fecha": df["fecha"].dt.strftime("%Y-%m-%d"), "Día": df["dia_semana"], "Tipo de día": df["tipo_dia"],
                         "Total": df["total"], "Clima": df["clima"].map(comun.NOMBRES_CLIMA), "Temp. media (°C)": df["temp_media"].round(1),
                         "% casual": df["pct_casual"].round(1), "Horas con registro": df["horas_registro"],
                         "Aviso": df["horas_registro"].map(marca)}).reset_index(drop=True)


def tabla_ranking(df: pd.DataFrame, mas: bool = True) -> pd.DataFrame:
    """Tabla legible del top 10 de ``df`` (más o menos bicicletas)."""
    return _fila_texto(ranking(df, N_RANKING, mas))


def tabla_diferencias(fecha, similares: pd.DataFrame) -> pd.DataFrame:
    """Referencia y parecidos con sus diferencias frente a la referencia (Δ = parecido − referencia)."""
    r = cargar().set_index("fecha").loc[pd.Timestamp(fecha).normalize()]
    base = pd.concat([cargar()[cargar()["fecha"] == r.name].assign(distancia=0.0), similares], ignore_index=True)
    t = _fila_texto(base)
    t.insert(0, "Rol", ["Referencia"] + [f"Parecido {i}" for i in range(1, len(base))])
    t.insert(4, "Δ total", (base["total"] - r["total"]).where(base["fecha"] != r.name))
    t["Distancia"] = base["distancia"].round(3)
    t["Δ temp. (°C)"] = (base["temp_media"] - r["temp_media"]).round(1).where(base["fecha"] != r.name)
    t["Δ humedad (pts)"] = (base["hum_media"] - r["hum_media"]).round(1).where(base["fecha"] != r.name)
    t["Δ viento (km/h)"] = (base["viento_medio"] - r["viento_medio"]).round(1).where(base["fecha"] != r.name)
    t["Δ % casual (pts)"] = (base["pct_casual"] - r["pct_casual"]).round(1).where(base["fecha"] != r.name)
    return t[["Rol", "Fecha", "Día", "Tipo de día", "Total", "Δ total", "Distancia", "Δ temp. (°C)", "Δ humedad (pts)", "Δ viento (km/h)",
              "Clima", "% casual", "Δ % casual (pts)", "Horas con registro", "Aviso"]]


def figura_parecidos(fecha, similares: pd.DataFrame) -> Figure:
    """Curvas de 24 h superpuestas: la referencia destacada y los parecidos tenues."""
    ref = cargar()
    r = ref[ref["fecha"] == pd.Timestamp(fecha).normalize()].iloc[0]
    fig = Figure(figsize=(9, 4.2), layout="constrained")
    ax = fig.subplots()
    horas = np.arange(24)
    colores = ["#d95f02", "#1b9e77", "#7570b3", "#e6ab02", "#66a61e"]
    for i, (_, s) in enumerate(similares.iterrows()):
        ax.plot(horas, s[COLS_HORA].to_numpy(float), color=colores[i % len(colores)], linewidth=1.3, alpha=0.8, marker="o", markersize=2.5,
                label=f"{s['fecha']:%Y-%m-%d} (d = {s['distancia']:.2f})")
    ax.plot(horas, r[COLS_HORA].to_numpy(float), color="#111111", linewidth=3, marker="o", markersize=4, label=f"Referencia {r['fecha']:%Y-%m-%d}")
    ax.set_title("Curvas de demanda de 24 h: referencia y días parecidos")
    ax.set_xlabel("Hora del día")
    ax.set_ylabel("Bicicletas por hora")
    ax.set_xticks(range(0, 24, 2))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    return fig


def avisos(df_filtro: pd.DataFrame, fecha, similares: pd.DataFrame, tipo=None) -> list:
    """Avisos del resultado: filtro vacío o chico, feriados, días con pocas horas, referencia incompleta."""
    out = []
    if len(df_filtro) == 0:
        return ["Ningún día cumple el filtro: amplíelo."]
    if len(df_filtro) < N_PARECIDOS + 1:
        out.append(f"El filtro deja solo {len(df_filtro)} días: no alcanzan para {N_PARECIDOS} parecidos.")
    if tipo == "feriado":
        out.append("Solo hay 21 feriados en el dataset: pocos días para comparar.")
    f = pd.Timestamp(fecha).normalize()
    r = cargar().set_index("fecha").loc[f]
    if r["horas_registro"] < POCAS_HORAS:
        out.append(f"La referencia {f.date()} tiene solo {int(r['horas_registro'])} de 24 horas registradas: su curva y su total están incompletos.")
    if (r["tipo_dia"] == "feriado"):
        out.append("La referencia es feriado: hay muy pocos feriados (21) para encontrar parecidos del mismo tipo.")
    if len(similares) == 0:
        out.append(f"No hay parecidos: ningún día del filtro comparte al menos {MIN_HORAS_COMUN} horas con registro con la referencia.")
    pocas = similares[similares["horas_registro"] < POCAS_HORAS]
    if len(pocas):
        out.append("Parecidos con pocas horas registradas: " + ", ".join(f"{d:%Y-%m-%d} ({int(h)} h)" for d, h in zip(pocas["fecha"], pocas["horas_registro"])) + ".")
    return out


def explorar(modo, tipo=None, estacion=None, mes=None, anio=None, clima=None, temp_min=None, temp_max=None, fecha=None) -> dict:
    """Aplica los filtros y calcula rankings, parecidos y avisos. Devuelve un dict con ``resumen``, ``top_mas``, ``top_menos``,
    ``figura``, ``diferencias`` y ``avisos``. ``ValueError`` si la fecha de referencia no es válida o no está en 2011-2012."""
    df = cargar()
    sel = filtrar(df, tipo, estacion, mes, anio, clima, temp_min, temp_max)
    res = {"resumen": f"**{len(sel)} de {len(df)} días cumplen el filtro.**", "top_mas": tabla_ranking(sel, True), "top_menos": tabla_ranking(sel, False),
           "figura": None, "diferencias": pd.DataFrame(), "avisos": []}
    if modo == MODO_CONDICIONES:
        res["avisos"].append(AVISO_CONDICIONES)
        return res
    f = validar_fecha(fecha)
    sim = parecidos(sel, f)
    res["avisos"] = avisos(sel, f, sim, tipo)
    if len(sim):
        res["figura"] = figura_parecidos(f, sim)
        res["diferencias"] = tabla_diferencias(f, sim)
    return res


def validar_fecha(fecha) -> pd.Timestamp:
    """Convierte ``fecha`` a ``Timestamp`` y exige que sea de 2011-01-01 a 2012-12-31. ``ValueError`` si no."""
    try:
        if isinstance(fecha, str):
            fecha = fecha.strip()[:10]
        f = pd.Timestamp(fecha, unit="s") if isinstance(fecha, (int, float)) else pd.Timestamp(fecha)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Fecha no válida: {fecha!r}. Use el formato AAAA-MM-DD.") from e
    if pd.isna(f):
        raise ValueError("Falta la fecha de referencia. Use el formato AAAA-MM-DD.")
    f = f.normalize()
    if not FECHA_MIN <= f <= FECHA_MAX:
        raise ValueError(f"La fecha {f.date()} está fuera del dataset: elija un día entre {FECHA_MIN.date()} y {FECHA_MAX.date()}.")
    return f


def _para_ui(modo, tipo, estacion, mes, anio, clima, temp_min, temp_max, fecha):
    try:
        r = explorar(modo, tipo, estacion, None if not _elige(mes) else mes, anio, None if not _elige(clima) else clima[0], temp_min, temp_max, fecha)
    except ValueError as e:
        return "", pd.DataFrame(), pd.DataFrame(), None, pd.DataFrame(), f"**{e}**"
    return r["resumen"], r["top_mas"], r["top_menos"], r["figura"], r["diferencias"], "\n".join(f"- {a}" for a in r["avisos"])


def construir(demo=None) -> None:
    """Arma los componentes de la pestaña dentro del ``gr.Blocks`` actual."""
    df = cargar()
    t_lo, t_hi = float(np.floor(df["temp_media"].min())), float(np.ceil(df["temp_media"].max()))
    gr.Markdown("Explore los 731 días del dataset (2011-2012): filtre, vea los días con más y menos bicicletas y compare un día con sus parecidos.")
    gr.Markdown(AVISO_DATASET)
    modo = gr.Radio([MODO_DEMANDA, MODO_CONDICIONES], value=MODO_DEMANDA, label="Modo de comparación")
    with gr.Row():
        tipo = gr.Dropdown([TODOS, "laboral", "fin de semana", "feriado"], value=TODOS, label="Tipo de día")
        estacion = gr.Dropdown([TODOS, "invierno", "primavera", "verano", "otoño"], value=TODOS, label="Estación")
        mes = gr.Dropdown([TODOS] + list(NOMBRES_MES.values()), value=TODOS, label="Mes")
        anio = gr.Dropdown([TODOS, "2011", "2012"], value=TODOS, label="Año")
        clima = gr.Dropdown([TODOS] + [f"{k}: {v}" for k, v in comun.NOMBRES_CLIMA.items()], value=TODOS, label="Clima predominante")
    with gr.Row():
        t_min = gr.Slider(t_lo, t_hi, value=t_lo, step=1, label="Temperatura media mínima (°C)")
        t_max = gr.Slider(t_lo, t_hi, value=t_hi, step=1, label="Temperatura media máxima (°C)")
    resumen = gr.Markdown()
    with gr.Row():
        top_mas = gr.Dataframe(label="10 días con más bicicletas (dentro del filtro)", interactive=False)
        top_menos = gr.Dataframe(label="10 días con menos bicicletas (dentro del filtro)", interactive=False)
    gr.Markdown("Elija el día de referencia escribiendo la fecha o haciendo clic en una fila de los rankings.")
    fecha = gr.DateTime(label="Día de referencia (AAAA-MM-DD)", include_time=False, type="string", value="2012-09-15")
    gr.Markdown(METRICA)
    figura = gr.Plot(label="Curvas superpuestas")
    avisos_md = gr.Markdown()
    diferencias = gr.Dataframe(label="Diferencias frente a la referencia (Δ = parecido − referencia)", interactive=False)

    entradas = [modo, tipo, estacion, mes, anio, clima, t_min, t_max, fecha]
    salidas = [resumen, top_mas, top_menos, figura, diferencias, avisos_md]
    mes_num = {v: k for k, v in NOMBRES_MES.items()}

    def correr(m, ti, es, me, an, cl, tn, tx, fe):
        return _para_ui(m, ti, es, mes_num.get(me, TODOS), an, cl, tn, tx, fe)

    gr.on(triggers=[c.change for c in entradas], fn=correr, inputs=entradas, outputs=salidas, show_progress="hidden")

    def elegir(evt: gr.SelectData):
        fila = evt.row_value
        return fila[0] if fila else gr.skip()

    for tabla in (top_mas, top_menos):
        tabla.select(elegir, None, fecha)
    if demo is not None:
        demo.load(correr, entradas, salidas)
