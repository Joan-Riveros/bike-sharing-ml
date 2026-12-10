"""App Gradio de la demo (plan de la Parte II, §5). Solo arma las pestañas: no tiene lógica de modelos.

Local: ``python app/app.py`` desde la raíz del repositorio. En el Space se lanza desde el ``app.py`` de la raíz. En Render: ``python app/app.py`` con la variable ``PORT`` (escucha en 0.0.0.0).
Para agregar una pestaña: crear ``app/pestanas/<nombre>.py`` con ``construir(demo)`` y añadirla a ``PESTANAS``.
"""
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import gradio as gr

from app.modelos_hf import asegurar_modelos
from app.pestanas import asistente, escenario, monitoreo, parecidos, reproducir, semana, simulador

PESTANAS = [("Reproducir un día real", reproducir), ("Próxima semana", semana), ("Simulador: después del dataset", simulador), ("¿Y si el clima cambia?", escenario), ("Monitoreo", monitoreo), ("Días parecidos", parecidos), ("Asistente", asistente)]


def construir_demo_error(mensaje: str) -> gr.Blocks:
    """Página mínima que muestra por qué no arrancó la demo (por ejemplo, modelos que no se pudieron descargar)."""
    with gr.Blocks(title="Demanda de bicicletas compartidas") as demo:
        gr.Markdown("# Demanda horaria de bicicletas compartidas\n"
                    f"**La demo no pudo arrancar.** {mensaje}\n\nCuando se corrija, reinicie el servicio (en Render: Manual Deploy > Restart service).")
    return demo


def construir_demo() -> gr.Blocks:
    """Descarga los modelos si faltan y devuelve el ``gr.Blocks`` con todas las pestañas.

    Si no se pueden obtener los modelos (falta ``HF_TOKEN``, sin permiso o sin red) no se cae sin mensaje: escribe el motivo en el log
    y devuelve una página que lo explica.
    """
    try:
        asegurar_modelos()
    except RuntimeError as e:
        print(f"ERROR al preparar los modelos: {e}", file=sys.stderr, flush=True)
        return construir_demo_error(str(e))
    with gr.Blocks(title="Demanda de bicicletas compartidas") as demo:
        gr.Markdown("# Demanda horaria de bicicletas compartidas\nDemo del proyecto *Bike Sharing Demand* (Capital Bikeshare, Washington D. C., 2011-2012).")
        with gr.Tabs():
            for titulo, modulo in PESTANAS:
                with gr.Tab(titulo):
                    modulo.construir(demo)
    return demo


def opciones_lanzamiento(entorno=None) -> dict:
    """Argumentos de ``demo.launch``. Sin ``PORT`` (local) no cambia nada: ``127.0.0.1:7860``. Con ``PORT`` (Render) escucha en ``0.0.0.0:PORT``."""
    entorno = os.environ if entorno is None else entorno
    puerto = entorno.get("PORT")
    if not puerto:
        return {}
    try:
        return {"server_name": "0.0.0.0", "server_port": int(puerto)}
    except ValueError as e:
        raise ValueError(f"La variable PORT debe ser un número de puerto, no {puerto!r}.") from e


demo = construir_demo()

if __name__ == "__main__":
    demo.launch(**opciones_lanzamiento())
