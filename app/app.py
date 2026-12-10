"""App Gradio de la demo (plan de la Parte II, §5). Solo arma las pestañas: no tiene lógica de modelos.

Local: ``python app/app.py`` desde la raíz del repositorio. En el Space se lanza desde el ``app.py`` de la raíz.
Para agregar una pestaña: crear ``app/pestanas/<nombre>.py`` con ``construir(demo)`` y añadirla a ``PESTANAS``.
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import gradio as gr

from app.modelos_hf import asegurar_modelos
from app.pestanas import escenario, monitoreo, parecidos, reproducir, semana, simulador

PESTANAS = [("Reproducir un día real", reproducir), ("Próxima semana", semana), ("Simulador: después del dataset", simulador), ("¿Y si el clima cambia?", escenario), ("Monitoreo", monitoreo), ("Días parecidos", parecidos)]


def construir_demo() -> gr.Blocks:
    """Descarga los modelos si faltan y devuelve el ``gr.Blocks`` con todas las pestañas."""
    asegurar_modelos()
    with gr.Blocks(title="Demanda de bicicletas compartidas") as demo:
        gr.Markdown("# Demanda horaria de bicicletas compartidas\nDemo del proyecto *Bike Sharing Demand* (Capital Bikeshare, Washington D. C., 2011-2012).")
        with gr.Tabs():
            for titulo, modulo in PESTANAS:
                with gr.Tab(titulo):
                    modulo.construir(demo)
    return demo


demo = construir_demo()

if __name__ == "__main__":
    demo.launch()
