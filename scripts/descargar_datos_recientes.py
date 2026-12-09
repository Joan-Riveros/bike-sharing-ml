"""S5-T8 (exploratorio): descarga y agrega a nivel horario un mes reciente de Capital Bikeshare y su clima de Open-Meteo.

Uso:
    python scripts/descargar_datos_recientes.py --mes 2026-11
    python scripts/descargar_datos_recientes.py --mes 2026-11 --dias-previos 28 --salida C:/ruta/fuera/del/repo

No guarda nada en el repositorio: todo va a ``%TEMP%/bike_recent`` (o a ``--salida``). Fuentes oficiales y publicas:
  - Viajes: https://s3.amazonaws.com/capitalbikeshare-data/AAAAMM-capitalbikeshare-tripdata.zip
    (https://capitalbikeshare.com/system-data; licencia: https://www.capitalbikeshare.com/data-license-agreement).
  - Clima: https://archive-api.open-meteo.com/v1/archive (Washington D.C., lat 38.9072, lon -77.0369).
Los archivos descargados se tratan solo como datos (CSV leido con pandas); no se ejecuta nada de su contenido.

Salidas (en ``<salida>``):
  - ``demanda_horaria_AAAA-MM.csv``: ``fecha_hora`` (hora local America/New_York, sin zona) y ``cnt`` (viajes iniciados en esa hora;
    las horas sin viajes quedan en 0, como en hour.csv las horas sin registro se tratan aparte).
  - ``clima_horario_AAAA-MM.csv``: esquema de ``src/predict.py`` mas ``fecha_hora`` (hr, weathersit, temp_c, atemp_c, hum_pct, windspeed_kmh).
Con ``--dias-previos N`` (por defecto 28) tambien se incluye el final del mes anterior, util para los lags y el nivel previo.
"""
import argparse
import io
import json
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL_VIAJES = "https://s3.amazonaws.com/capitalbikeshare-data/{mes}-capitalbikeshare-tripdata.zip"
URL_CLIMA = "https://archive-api.open-meteo.com/v1/archive"
LAT, LON, ZONA = 38.9072, -77.0369, "America/New_York"
VARIABLES = "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code"

# Codigo WMO (Open-Meteo) -> weathersit del dataset UCI, segun data/raw/Readme.txt:
#   1 despejado/pocas nubes/parcialmente nublado; 2 neblina + nublado; 3 nieve ligera o lluvia ligera (con tormenta/nubes dispersas);
#   4 lluvia fuerte, granizo/hielo, tormenta fuerte, nieve + niebla.
WMO_A_WEATHERSIT = {
    0: 1, 1: 1, 2: 1,                          # despejado, mayormente despejado, parcialmente nublado
    3: 2, 45: 2, 48: 2,                        # cubierto, niebla (neblina)
    51: 3, 53: 3, 55: 3, 56: 3, 57: 3,         # llovizna (y llovizna helada)
    61: 3, 63: 3, 71: 3, 73: 3, 77: 3,         # lluvia ligera/moderada, nieve ligera/moderada, granos de nieve
    80: 3, 81: 3, 85: 3, 95: 3,                # chubascos ligeros/moderados, chubascos de nieve ligeros, tormenta
    65: 4, 66: 4, 67: 4, 75: 4, 82: 4, 86: 4,  # lluvia fuerte, lluvia helada, nieve fuerte, chubascos violentos
    96: 4, 99: 4,                              # tormenta con granizo
}


def descargar(url: str, destino: Path) -> Path:
    """Descarga ``url`` a ``destino`` (se reutiliza si ya existe)."""
    if destino.exists() and destino.stat().st_size > 0:
        return destino
    req = urllib.request.Request(url, headers={"User-Agent": "bike-sharing-ml-estudiantil"})
    with urllib.request.urlopen(req, timeout=120) as r, open(destino, "wb") as f:
        while bloque := r.read(1 << 20):
            f.write(bloque)
    return destino


def demanda_horaria(zip_path: Path) -> tuple:
    """Agrega los viajes por hora de INICIO (hora local de ``started_at``). Devuelve (serie horaria, n_viajes)."""
    with zipfile.ZipFile(zip_path) as z:
        nombres = [n for n in z.namelist() if n.lower().endswith(".csv") and not n.startswith("__MACOSX")]
        partes = []
        for n in nombres:
            with z.open(n) as f:
                partes.append(pd.read_csv(io.TextIOWrapper(f, encoding="utf-8"), usecols=["started_at"]))
    t = pd.to_datetime(pd.concat(partes)["started_at"], errors="coerce").dropna()
    serie = t.dt.floor("h").value_counts().sort_index()
    idx = pd.date_range(serie.index.min().normalize(), serie.index.max().normalize() + pd.Timedelta(hours=23), freq="h")
    return serie.reindex(idx, fill_value=0).rename("cnt").rename_axis("fecha_hora"), len(t)


def clima_horario(inicio: str, fin: str) -> pd.DataFrame:
    """Clima horario de Open-Meteo (archivo historico) mapeado al esquema de ``src/predict.py``."""
    url = (f"{URL_CLIMA}?latitude={LAT}&longitude={LON}&start_date={inicio}&end_date={fin}&hourly={VARIABLES}"
           f"&timezone={ZONA.replace('/', '%2F')}&wind_speed_unit=kmh&temperature_unit=celsius")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "bike-sharing-ml-estudiantil"}), timeout=60) as r:
        h = json.load(r)["hourly"]
    d = pd.DataFrame(h)
    d["fecha_hora"] = pd.to_datetime(d.pop("time"))
    d["hr"] = d["fecha_hora"].dt.hour
    d["weathersit"] = d["weather_code"].map(WMO_A_WEATHERSIT)
    return d.rename(columns={"temperature_2m": "temp_c", "apparent_temperature": "atemp_c",
                             "relative_humidity_2m": "hum_pct", "wind_speed_10m": "windspeed_kmh"})[
        ["fecha_hora", "hr", "weathersit", "temp_c", "atemp_c", "hum_pct", "windspeed_kmh", "weather_code"]]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mes", required=True, help="mes a descargar, AAAA-MM")
    ap.add_argument("--dias-previos", type=int, default=28, help="dias del mes anterior a incluir (0 = solo el mes)")
    ap.add_argument("--salida", default=str(Path(tempfile.gettempdir()) / "bike_recent"), help="carpeta de salida (fuera del repo)")
    a = ap.parse_args(argv)
    salida = Path(a.salida)
    if (Path.cwd() / "scripts").exists() and Path(os.path.abspath(salida)).is_relative_to(Path.cwd()):
        raise SystemExit("La carpeta de salida debe estar fuera del repositorio.")
    salida.mkdir(parents=True, exist_ok=True)
    mes = pd.Period(a.mes, "M")
    meses = [mes - 1, mes] if a.dias_previos > 0 else [mes]
    series, total = [], 0
    for m in meses:
        etiqueta = m.strftime("%Y%m")
        zp = descargar(URL_VIAJES.format(mes=etiqueta), salida / f"{etiqueta}.zip")
        s, n = demanda_horaria(zp)
        print(f"{etiqueta}: {n:,} viajes, {len(s)} horas, {zp.stat().st_size / 1e6:.1f} MB zip")
        series.append(s)
        total += n
    dem = pd.concat(series)
    dem = dem[~dem.index.duplicated()].sort_index()
    desde = mes.start_time - pd.Timedelta(days=a.dias_previos)
    dem = dem[(dem.index >= desde) & (dem.index < mes.end_time.normalize() + pd.Timedelta(days=1))]
    dem.to_csv(salida / f"demanda_horaria_{a.mes}.csv")
    cli = clima_horario(desde.strftime("%Y-%m-%d"), mes.end_time.strftime("%Y-%m-%d"))
    cli.to_csv(salida / f"clima_horario_{a.mes}.csv", index=False)
    print(f"Demanda: {len(dem)} horas, {int(dem.sum()):,} viajes; clima: {len(cli)} horas, "
          f"{cli.isna().any(axis=1).sum()} con valores vacios. Salida en {salida}")


if __name__ == "__main__":
    main()
