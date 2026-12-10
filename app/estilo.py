"""Estilo visual de la demo: tema Gradio, CSS global y cabecera. Solo presentación (no toca cifras ni lógica).

En Gradio 6 ``theme`` y ``css`` se pasan a ``demo.launch(**opciones_visuales())``, no a ``gr.Blocks``.
Clases CSS para las pestañas: ``.tarjeta-cifra`` (con ``.fila-tarjetas`` como contenedor), ``.aviso-discreto`` y ``.boton-ejemplo``.
"""
import gradio as gr

# Fuentes del sistema: la demo no depende de Google Fonts (funciona sin red).
FUENTES = ["system-ui", "Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif"]
FUENTES_MONO = ["ui-monospace", "Consolas", "Menlo", "monospace"]

PETROLEO = gr.themes.Color(c50="#effafa", c100="#d3f1f1", c200="#a9e2e3", c300="#73cbcd", c400="#3eaeb2", c500="#26929a",
                           c600="#1c747e", c700="#1b5d66", c800="#1b4d55", c900="#1a4249", c950="#0b2a30", name="petroleo")
VERDE = gr.themes.Color(c50="#f1faf1", c100="#dff3df", c200="#c0e6c1", c300="#92d194", c400="#5db561", c500="#3b9a40", c600="#2c7c31",
                        c700="#256229", c800="#214e25", c900="#1d4121", c950="#0b230e", name="verde")


def crear_tema():
    """Tema sobrio: primario azul petróleo, acento verde, radios medianos y sombras suaves."""
    return gr.themes.Soft(primary_hue=PETROLEO, secondary_hue=VERDE, neutral_hue=gr.themes.colors.slate,
                          font=FUENTES, font_mono=FUENTES_MONO, radius_size=gr.themes.sizes.radius_md).set(
        body_background_fill="#f6f8f9",
        block_shadow="0 1px 2px rgba(16, 42, 51, 0.06)",
        button_primary_background_fill="*primary_600",
        button_primary_background_fill_hover="*primary_700",
        button_primary_text_color="white",
        button_secondary_background_fill="white",
        button_secondary_border_color="*primary_300",
        button_secondary_text_color="*primary_700",
    )


CSS = """
:root { --titulo-app: #1b4d55; --verde-app: #256229; }
.dark { --titulo-app: #8fd6d9; --verde-app: #8fd39a; }
.gradio-container { max-width: 1320px !important; margin: 0 auto; }

/* Cabecera */
.cabecera h1 { margin: 0 0 4px 0; font-size: 1.7rem; font-weight: 700; color: var(--titulo-app); letter-spacing: -0.01em; }
.cabecera .subtitulo { margin: 0 0 12px 0; color: var(--body-text-color-subdued); font-size: 0.98rem; }
.cabecera .produccion { margin: 8px 0 0 0; color: var(--body-text-color-subdued); font-size: 0.85rem; }
.cabecera .produccion b { color: var(--verde-app); }

/* Tarjetas de cifra: valor grande y etiqueta pequeña; filas con flex y wrap */
.fila-tarjetas { display: flex; flex-wrap: wrap; gap: 10px; margin: 6px 0; }
.tarjeta-cifra { flex: 1 1 180px; min-width: 150px; box-sizing: border-box; padding: 10px 14px; background: var(--block-background-fill);
                 border: 1px solid var(--border-color-primary); border-left: 4px solid #26929a; border-radius: 10px;
                 box-shadow: 0 1px 2px rgba(16, 42, 51, 0.06); }
.tarjeta-cifra .valor { display: block; font-size: 1.5rem; font-weight: 700; line-height: 1.2; color: var(--titulo-app); }
.tarjeta-cifra .etiqueta { display: block; margin-top: 2px; font-size: 0.78rem; color: var(--body-text-color-subdued); }
.tarjeta-cifra.acento { border-left-color: #3b9a40; }
.tarjeta-cifra .tarjeta-valor strong { display: block; font-size: 1.5rem; font-weight: 700; line-height: 1.2; color: var(--titulo-app); }
.tarjeta-cifra .tarjeta-etiqueta small { display: block; margin-top: 2px; font-size: 0.78rem; color: var(--body-text-color-subdued); }
.tarjeta-cifra.acento .valor { color: var(--verde-app); }

/* Aviso discreto: texto pequeño gris, fondo suave, borde izquierdo de color */
.aviso-discreto { font-size: 0.85rem; color: var(--body-text-color-subdued); background: var(--background-fill-secondary); border-left: 3px solid #26929a;
                  border-radius: 6px; padding: 8px 12px; margin: 6px 0; }
.aviso-discreto p { margin: 0; color: inherit; font-size: inherit; }

/* Botón de ejemplo: botón secundario pequeño tipo chip */
.boton-ejemplo { min-width: 0 !important; }
button.boton-ejemplo, .boton-ejemplo > button { padding: 3px 12px !important; font-size: 0.82rem !important; line-height: 1.4 !important;
                                                 border-radius: 999px !important; background: var(--block-background-fill) !important;
                                                 border: 1px solid #73cbcd !important; color: var(--titulo-app) !important; box-shadow: none !important; }
button.boton-ejemplo:hover, .boton-ejemplo > button:hover { background: var(--background-fill-secondary) !important; border-color: #26929a !important; }

/* Pestañas: que las 7 queden visibles sin el menú «...» y puedan envolver en dos líneas */
.tab-wrapper { height: auto !important; padding-bottom: 0 !important; }
.tab-container { height: auto !important; flex-wrap: wrap !important; row-gap: 2px; }
.tab-container button[role="tab"] { padding: 6px 10px !important; font-size: 0.9rem !important; white-space: normal !important;
                                    line-height: 1.25 !important; height: auto !important; min-height: 34px; }
"""


def cabecera_html() -> str:
    """Título, subtítulo y franja de tres tarjetas con cifras ya documentadas en el informe, más la línea de producción."""
    return (
        '<div class="cabecera">'
        "<h1>Demanda horaria de bicicletas compartidas</h1>"
        '<p class="subtitulo">Demo del proyecto <i>Bike Sharing Demand</i> (Capital Bikeshare, Washington D. C., 2011-2012).</p>'
        '<div class="fila-tarjetas">'
        '<div class="tarjeta-cifra"><span class="valor">0.3103</span><span class="etiqueta">Test RMSLE ensamble</span></div>'
        '<div class="tarjeta-cifra"><span class="valor">0.3505</span><span class="etiqueta">Parte I</span></div>'
        '<div class="tarjeta-cifra acento"><span class="valor">&minus;11 %</span>'
        '<span class="etiqueta">Mejora (IC95 &minus;0.050 a &minus;0.030)</span></div>'
        "</div>"
        '<p class="produccion">Producción: <b>LightGBM</b></p>'
        "</div>"
    )


def opciones_visuales() -> dict:
    """Argumentos de ``demo.launch`` con el tema y el CSS global."""
    return {"theme": crear_tema(), "css": CSS}
