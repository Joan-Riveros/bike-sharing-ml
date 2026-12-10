"""S9-UX-B: claridad dentro de las pestañas (tarjetas de cifras, aviso de disponibilidad, botones de ejemplo, Enter en el asistente)."""
import gradio as gr
import pandas as pd
import pytest

from app import comun
from app.pestanas import asistente, escenario, monitoreo, parecidos, reproducir, semana, simulador, tarjetas
from src import servicio


def _bloques(modulo):
    with gr.Blocks() as demo:
        modulo.construir(demo)
    return demo


def _componentes(demo, tipo):
    return [b for b in demo.blocks.values() if isinstance(b, tipo)]


def _con_clase(demo, tipo, clase):
    return [b for b in _componentes(demo, tipo) if clase in (b.elem_classes or [])]


# --- tarjetas
def test_tarjeta_html_escapa_y_lleva_valor_y_etiqueta():
    h = tarjetas.tarjeta_html("0.311", "RMSLE <del día>")
    assert "0.311" in h and "&lt;del día&gt;" in h and "<del" not in h


def test_tarjetas_vacias_y_html_tienen_el_mismo_largo():
    assert tarjetas.tarjetas_vacias(3) == ["", "", ""]
    assert len(tarjetas.html_tarjetas([("1", "a"), ("2", "b")])) == 2


def test_cifras_de_reproducir_coinciden_con_el_texto():
    r = reproducir.reproducir_dia("2012-09-19")
    texto = reproducir.texto_metricas(r["metricas"])
    valores = [v for v, _ in reproducir.cifras(r["metricas"])]
    assert len(valores) == 4 and all(v in texto for v in valores)


def test_reproducir_para_ui_devuelve_cuatro_tarjetas_primero():
    salida = reproducir._para_ui("2012-09-19", [])
    assert len(salida) == 9 and all(isinstance(t, str) and t for t in salida[:4])
    vacia = reproducir._para_ui("2013-05-05", [])                 # fecha fuera del test: tarjetas vacías y el error en el aviso
    assert vacia[:4] == ("", "", "", "") and "**" in vacia[-1]


def test_cifras_de_semana_escenario_simulador_y_parecidos_coinciden_con_el_texto():
    rs = semana.reproducir_semana("2012-09-17")
    texto = semana.texto_resumen(rs)
    assert all(v.split(" ")[0] in texto for v, _ in semana.cifras(rs)[1:]) and semana.cifras(rs)[0][0] in texto
    e = escenario.simular("2012-09-19", (3, 3, 3, 3), -2.0, 20.0, 5.0)
    assert [v for v, _ in escenario.cifras(e)][:2] == [comun.miles(e["original"].sum()), comun.miles(e["modificada"].sum())]
    s = simulador.simular(simulador.leer_entradas(simulador.tabla_entrada(2)))
    assert all(v in s["resumen"] for v, _ in simulador.cifras(s)[:1]) and len(simulador.cifras(s)) == 3
    p = parecidos.explorar(parecidos.MODO_DEMANDA, tipo="laboral", fecha="2012-09-15")
    c = parecidos.cifras(p)
    assert c[0][0].endswith(f"de {len(parecidos.cargar())}") and c[2][0] == "5"
    assert len(parecidos._para_ui(parecidos.MODO_DEMANDA, "laboral", "todos", None, "todos", None, -10, 50, "2012-09-15")) == 9


def test_cifras_de_monitoreo_coinciden_con_el_resumen():
    datos = monitoreo.cargar()
    for regla in monitoreo.REGLAS.values():
        cifras = monitoreo.cifras(datos, regla)
        resumen = monitoreo.texto_resumen(datos, regla)
        assert cifras[0][0] in resumen and len(cifras) == 4
        assert int(cifras[1][0]) == int((monitoreo.eventos_regla(datos, regla)["tipo"] == "error_rmsle").sum())
    assert len(monitoreo.tarjetas_vista(list(monitoreo.REGLAS)[0])) == 4


def test_cada_pestana_con_resultados_tiene_su_fila_de_tarjetas():
    for modulo, n in [(reproducir, 4), (semana, 3), (escenario, 3), (simulador, 3), (monitoreo, 4), (parecidos, 3)]:
        assert len(_con_clase(_bloques(modulo), gr.HTML, "tarjeta-cifra")) == n, modulo.__name__


# --- aviso de disponibilidad
def test_sin_modelos_pesados_aviso_breve_y_detalle_en_acordeon_cerrado(monkeypatch):
    monkeypatch.setattr(servicio, "motivos_no_disponibles", lambda uso="evaluacion": {"gru": "falta torch", "tcn": "falta torch"})
    for modulo in (reproducir, semana):
        demo = _bloques(modulo)
        avisos = _con_clase(demo, gr.Markdown, "aviso-discreto")
        assert len(avisos) == 1 and avisos[0].value == tarjetas.AVISO_BREVE and "0.3103" in avisos[0].value
        acordeones = [a for a in _componentes(demo, gr.Accordion) if a.label == "Ver modelos no disponibles"]
        assert len(acordeones) == 1 and acordeones[0].open is False
        textos = [b.value for b in _componentes(demo, gr.Markdown) if isinstance(b.value, str)]
        assert any("GRU" in t and "falta torch" in t for t in textos)


def test_con_todos_los_modelos_no_hay_aviso(monkeypatch):
    monkeypatch.setattr(servicio, "motivos_no_disponibles", lambda uso="evaluacion": {})
    for modulo in (reproducir, semana):
        demo = _bloques(modulo)
        assert not _con_clase(demo, gr.Markdown, "aviso-discreto")
        assert not [a for a in _componentes(demo, gr.Accordion) if a.label == "Ver modelos no disponibles"]


# --- botones de ejemplo
def test_botones_de_ejemplo_de_dias_llevan_la_clase():
    for modulo in (reproducir, escenario):
        assert len(_con_clase(_bloques(modulo), gr.Button, "boton-ejemplo")) == len(comun.EJEMPLOS)


# --- asistente
def _funciones_por_evento(demo):
    """``{(etiqueta del componente, evento): [fn, ...]}`` de las dependencias de un ``gr.Blocks``."""
    out = {}
    for f in demo.fns.values():
        for bid, evento in f.targets:
            c = demo.blocks.get(bid)
            out.setdefault((getattr(c, "label", None) or getattr(c, "value", None), evento), []).append(f.fn)
    return out


def test_asistente_enter_envia_con_el_mismo_handler_que_el_boton():
    demo = _bloques(asistente)
    caja = _componentes(demo, gr.Textbox)[0]
    assert caja.lines == 1 and caja.max_length == asistente.asistente.MAX_PREGUNTA   # una línea: Enter envía
    por_evento = _funciones_por_evento(demo)
    enviar = por_evento[("Preguntar", "click")]
    submit = [fns for (etiqueta, ev), fns in por_evento.items() if ev == "submit"]
    assert len(enviar) == 1 and len(submit) == 1 and submit[0] == enviar


def test_asistente_ejemplos_son_botones_que_rellenan_y_envian():
    demo = _bloques(asistente)
    botones = _con_clase(demo, gr.Button, "boton-ejemplo")
    assert [b.value for b in botones] == asistente.EJEMPLOS
    por_evento = _funciones_por_evento(demo)
    for e in asistente.EJEMPLOS:
        assert por_evento[(e, "click")][0]() == e                  # el clic rellena la caja con la pregunta
    # cada clic encadena (then) exactamente un envío con el mismo handler que el botón «Preguntar»
    n_envios = sum(1 for f in demo.fns.values() if f.fn is asistente._para_ui)
    assert n_envios == 2 + len(asistente.EJEMPLOS)      # botón, Enter y un then por ejemplo


def test_asistente_un_envio_cuenta_una_sola_vez(monkeypatch):
    llamadas = []

    def falso(pregunta, historial=None, sesion=""):
        llamadas.append((pregunta, sesion))
        return {"modo": "solo_busqueda", "respuesta": "r", "fragmentos": [], "proveedor": None}

    monkeypatch.setattr(asistente.asistente, "responder", falso)
    salida = asistente._para_ui("¿Cómo funciona el monitoreo?", [], None)
    assert len(llamadas) == 1 and salida[0] == "r"


def test_asistente_conserva_los_limites_de_uso():
    assert asistente.asistente.MAX_PREGUNTA == 500 and asistente.asistente.LIMITE_SESION == 20 and asistente.asistente.LIMITE_GLOBAL_MIN == 10
    r = asistente.preguntar("x" * 501)
    assert "500" in r["respuesta"] or r["modo"] == "solo_busqueda"
