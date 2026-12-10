"""Pestaña 7: «Asistente» (S7-T5). Pregunta sobre el proyecto y recibe una respuesta con la ficha o sección citada.

Recupera fragmentos de la documentación con BM25 local (``src/rag/buscar.py``, sobre ``reports/app/rag_corpus.jsonl``) y, si el
servicio tiene ``ANTHROPIC_API_KEY`` o credenciales de AWS (Amazon Bedrock), los redacta con Claude Haiku 5.5. Sin acceso, o si la llamada falla, muestra los fragmentos
con su fuente («solo búsqueda»). Los límites de uso (longitud, por sesión y por minuto) están en ``src/rag/asistente.py``.
"""
import gradio as gr

from src.rag import asistente

AVISO = "Responde solo con la documentación del proyecto; puede equivocarse: verifica en la ficha citada."
EJEMPLOS = [
    "¿Por qué el ensamble no está en producción?",
    "¿Por qué la GRU no supera a LightGBM?",
    "¿Qué aporta Chronos-2 si por sí solo es peor?",
    "¿Por qué los análogos quedaron solo como respaldo parcial y no como el respaldo del sistema?",
    "¿Cómo funciona el monitoreo?",
    "¿Por qué el PSI no sirve como alarma?",
]
MODOS = {"claude": "Modo: **con Claude Haiku 5.5** (redactado a partir de los fragmentos)",
         "solo_busqueda": "Modo: **solo búsqueda** (fragmentos de la documentación, sin redacción de Claude)"}


def texto_modo(modo: str, proveedor=None) -> str:
    """Indicador de modo; con Claude añade el proveedor: «(Amazon Bedrock)» o «(API de Anthropic)»."""
    if modo == "claude" and proveedor in asistente.NOMBRES_PROVEEDOR:
        return f"Modo: **con Claude Haiku 5.5 ({asistente.NOMBRES_PROVEEDOR[proveedor]})** (redactado a partir de los fragmentos)"
    return MODOS[modo]
MAX_MOSTRAR = 1200


def formatear_fragmentos(fragmentos: list) -> str:
    """Fragmentos citados en markdown: título, fuente y el comienzo del texto."""
    if not fragmentos:
        return "_Sin fragmentos._"
    bloques = []
    for f in fragmentos:
        txt = f["texto"].replace("```", "").strip()
        if len(txt) > MAX_MOSTRAR:
            txt = txt[:MAX_MOSTRAR].rsplit(" ", 1)[0] + " ..."
        bloques.append(f"**{f['titulo']}**  \n`{f['fuente']}` (puntaje {f.get('puntaje', 0):.1f})\n\n```text\n{txt}\n```")
    return "\n\n---\n\n".join(bloques)


def preguntar(pregunta: str, historial=None, sesion: str = "") -> dict:
    """Envoltura de ``asistente.responder`` con los textos de la interfaz. Devuelve ``respuesta``, ``modo_texto``, ``fragmentos_md``, ``historial``."""
    r = asistente.responder(pregunta, historial, sesion=sesion)
    historial = list(historial or [])
    if r["modo"] == "claude":
        historial.append((pregunta.strip(), r["respuesta"]))
    return {"respuesta": r["respuesta"], "modo_texto": texto_modo(r["modo"], r.get("proveedor")), "fragmentos_md": formatear_fragmentos(r["fragmentos"]),
            "historial": historial[-asistente.MAX_TURNOS:], "modo": r["modo"]}


def _para_ui(pregunta, historial, request: gr.Request = None):
    sesion = getattr(request, "session_hash", "") or ""
    r = preguntar(pregunta, historial, sesion)
    return r["respuesta"], r["modo_texto"], r["fragmentos_md"], r["historial"]


def construir(demo=None) -> None:
    """Arma los componentes de la pestaña dentro del ``gr.Blocks`` actual."""
    gr.Markdown("Pregunte sobre las decisiones, resultados y el sistema del proyecto.")
    gr.Markdown(AVISO, elem_classes=["aviso-discreto"])
    with gr.Accordion("Cómo leer esta pestaña", open=False):
        gr.Markdown("La búsqueda es local; la redacción con Claude solo se activa si el servicio tiene configurado su acceso "
                    "(API de Anthropic o Amazon Bedrock). Sin acceso se muestran los fragmentos de la documentación con su fuente. "
                    f"Límites de uso: {asistente.MAX_PREGUNTA} caracteres por pregunta; {asistente.LIMITE_SESION} preguntas a Claude por sesión "
                    f"y {asistente.LIMITE_GLOBAL_MIN} por minuto en todo el servicio.")
    # lines=1: con más de una línea, Enter inserta un salto y solo Mayús+Enter envía; con una línea Enter envía (y la caja crece hasta max_lines)
    pregunta = gr.Textbox(label=f"Pregunta (máximo {asistente.MAX_PREGUNTA} caracteres; Enter envía)", max_length=asistente.MAX_PREGUNTA, lines=1, max_lines=4,
                          placeholder="Por ejemplo: ¿Por qué el ensamble no está en producción?")
    boton = gr.Button("Preguntar", variant="primary")
    gr.Markdown("**Preguntas de ejemplo** (de la guía de defensa; un clic la rellena y la envía)")
    botones = [gr.Button(e, size="sm", elem_classes=["boton-ejemplo"]) for e in EJEMPLOS]
    modo = gr.Markdown()
    respuesta = gr.Markdown(label="Respuesta")
    with gr.Accordion("Fragmentos citados (fuente de la respuesta)", open=False):
        fragmentos = gr.Markdown()
    historial = gr.State([])
    salidas = [respuesta, modo, fragmentos, historial]
    boton.click(_para_ui, [pregunta, historial], salidas)
    pregunta.submit(_para_ui, [pregunta, historial], salidas)
    for e, b in zip(EJEMPLOS, botones):
        b.click(lambda texto=e: texto, None, pregunta).then(_para_ui, [pregunta, historial], salidas)
