"""Utilidades compartidas de la app: fechas del test, cifras, avisos y gráficos (matplotlib)."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

FECHA_MIN = pd.Timestamp("2012-07-01")
FECHA_MAX = pd.Timestamp("2012-12-31")

# Días de ejemplo (todos del test). Criterios de elección: ver el informe de S5-T7.
EJEMPLOS = {
    "Día normal": "2012-09-19",           # día laboral de septiembre, sin lluvia, 24 h con registro, demanda mediana
    "Día de lluvia": "2012-10-02",        # día laboral completo con más horas de weathersit >= 3 (14), salvo Navidad
    "Feriado (Labor Day)": "2012-09-03",
    "Huracán Sandy (30-oct)": "2012-10-30",
}

AVISO_FIJO = ("**Antes de interpretar:** la demanda es el total de la ciudad (no por estación); el clima observado "
              "hace de pronóstico; el modelo se entrenó con datos hasta el 30/06/2012 y estos días nunca los vio.")

NOMBRES_CLIMA = {1: "Despejado o pocas nubes", 2: "Nublado o con niebla", 3: "Lluvia o nieve ligera", 4: "Lluvia fuerte o tormenta"}

AVISO_DESPLIEGUE_LIGERO = ("**Despliegue gratuito:** en el despliegue gratuito solo está LightGBM; el ensamble se evaluó en el informe (test 0.3103).")

# Predictores de evaluación que necesitan torch (o Chronos-2) y que el despliegue ligero (Render, sin torch) no trae.
_PREDICTORES_PESADOS = ("gru", "tcn", "chronos2", "ensamble")


def aviso_despliegue_ligero() -> str:
    """``AVISO_DESPLIEGUE_LIGERO`` si en este entorno falta alguno de GRU, TCN, Chronos-2 o el ensamble; cadena vacía si están todos."""
    from src import servicio  # import local: comun también lo usan funciones puras que no necesitan el servicio
    motivos = servicio.motivos_no_disponibles("evaluacion")
    return AVISO_DESPLIEGUE_LIGERO if any(n in motivos for n in _PREDICTORES_PESADOS) else ""


COLOR_PRED, COLOR_MOD, COLOR_REAL = "#1f5fa8", "#d95f02", "#8a8a8a"


def validar_fecha_test(fecha) -> pd.Timestamp:
    """Convierte ``fecha`` (texto, fecha o marca de tiempo) a ``Timestamp`` y exige que sea del test (2012-07-01 a 2012-12-31)."""
    try:
        if isinstance(fecha, str):
            fecha = fecha.strip()[:10]
        f = pd.Timestamp(fecha, unit="s") if isinstance(fecha, (int, float)) else pd.Timestamp(fecha)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Fecha no válida: {fecha!r}. Use el formato AAAA-MM-DD.") from e
    if pd.isna(f):
        raise ValueError("Falta la fecha. Use el formato AAAA-MM-DD.")
    f = f.normalize()
    if not FECHA_MIN <= f <= FECHA_MAX:
        raise ValueError(f"La fecha {f.date()} está fuera del test: elija un día entre {FECHA_MIN.date()} y {FECHA_MAX.date()} "
                         "(días que el modelo de evaluación nunca vio).")
    return f


def miles(x, decimales: int = 0) -> str:
    """Formatea con separador de miles (espacio) y el número de decimales pedido."""
    return f"{x:,.{decimales}f}".replace(",", " ")


def rmsle_dia(real, pred) -> float:
    """RMSLE entre dos series de 24 h; ignora las horas sin registro (real NaN). NaN si no hay ninguna."""
    real, pred = np.asarray(real, float), np.clip(np.asarray(pred, float), 0, None)
    ok = ~np.isnan(real)
    if not ok.any():
        return float("nan")
    return float(np.sqrt(np.mean((np.log1p(real[ok]) - np.log1p(pred[ok])) ** 2)))


def figura_curvas(horas, series: list, titulo: str) -> Figure:
    """Gráfico de 24 h. ``series``: lista de ``(etiqueta, valores, color, estilo)``; estilo ``"tenue"`` dibuja la referencia."""
    fig = Figure(figsize=(9, 4.2), layout="constrained")
    ax = fig.subplots()
    for etiqueta, valores, color, estilo in series:
        if estilo == "tenue":
            ax.plot(horas, valores, color=color, linestyle="--", marker="o", markersize=3, linewidth=1.2, alpha=0.7, label=etiqueta)
        else:
            ax.plot(horas, valores, color=color, linewidth=2.2, label=etiqueta)
    ax.set_title(titulo)
    ax.set_xlabel("Hora del día")
    ax.set_ylabel("Bicicletas por hora")
    ax.set_xticks(range(0, 24, 2))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    return fig
