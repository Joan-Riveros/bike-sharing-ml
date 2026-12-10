"""Piezas de presentación compartidas por las pestañas: tarjetas de cifras, aviso de disponibilidad y botones de ejemplo.

El CSS de las clases ``tarjeta-cifra``, ``aviso-discreto`` y ``boton-ejemplo`` lo define ``app/estilo.py``; sin él las piezas
siguen siendo legibles (valor en negrita sobre la etiqueta).
"""
from html import escape

import gradio as gr

AVISO_BREVE = "Despliegue gratuito: solo LightGBM; el ensamble se evaluó en el informe (test 0.3103)."


def tarjeta_html(valor, etiqueta: str) -> str:
    """HTML de una tarjeta: ``valor`` grande y ``etiqueta`` pequeña (ambos escapados)."""
    return (f'<div class="tarjeta-valor"><strong>{escape(str(valor))}</strong></div>'
            f'<div class="tarjeta-etiqueta"><small>{escape(str(etiqueta))}</small></div>')


def html_tarjetas(cifras) -> list:
    """Lista de HTML (una por tarjeta) a partir de pares ``(valor, etiqueta)``."""
    return [tarjeta_html(v, e) for v, e in cifras]


def crear_tarjetas(n: int, valores=None) -> list:
    """Fila de ``n`` tarjetas (``gr.HTML`` con clase ``tarjeta-cifra``) dentro del contenedor actual; vacías o con los HTML de ``valores``."""
    valores = valores or [""] * n
    with gr.Row():
        return [gr.HTML(v, elem_classes=["tarjeta-cifra"]) for v in valores]


def tarjetas_vacias(n: int) -> list:
    """Valores para dejar ``n`` tarjetas sin contenido (por ejemplo cuando la entrada no es válida)."""
    return [""] * n


def aviso_disponibilidad(hay_aviso: bool, detalle_md: str = "") -> None:
    """Aviso breve (``aviso-discreto``) y, si hay ``detalle_md``, un acordeón cerrado «Ver modelos no disponibles». Sin aviso, no dibuja nada."""
    if not hay_aviso:
        return
    gr.Markdown(AVISO_BREVE, elem_classes=["aviso-discreto"])
    if detalle_md:
        with gr.Accordion("Ver modelos no disponibles", open=False):
            gr.Markdown(detalle_md)


def botones_ejemplo(nombres) -> dict:
    """Fila de botones de ejemplo (``boton-ejemplo``): ``{nombre: gr.Button}``."""
    with gr.Row():
        return {n: gr.Button(n, size="sm", elem_classes=["boton-ejemplo"]) for n in nombres}
