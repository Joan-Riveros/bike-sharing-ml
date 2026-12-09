"""Genera ``reports/app/dias.csv`` (S7-T2): una fila por día (2011-01-01 a 2012-12-31) para la pestaña «Días parecidos».

    python scripts/generar_tabla_dias.py

Columnas descriptivas (casual y registered solo se muestran, nunca son entradas de un modelo; plan §2.2) y la curva de
24 h de ``cnt`` en ``h00``..``h23`` (NaN en las horas sin registro). Las variables meteorológicas se pasan a unidades
físicas con ``src.predict.ESCALAS`` y se promedian sobre las horas con registro.
"""
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.data_loader import load_data
from src.predict import ESCALAS

SALIDA = RAIZ / "reports" / "app" / "dias.csv"
ESTACIONES = {1: "invierno", 2: "primavera", 3: "verano", 4: "otoño"}
DIAS = {0: "domingo", 1: "lunes", 2: "martes", 3: "miércoles", 4: "jueves", 5: "viernes", 6: "sábado"}
COLS_HORA = [f"h{h:02d}" for h in range(24)]


def _tipo_dia(holiday: int, workingday: int) -> str:
    return "feriado" if holiday == 1 else ("laboral" if workingday == 1 else "fin de semana")


def _clima_predominante(s: pd.Series) -> float:
    """``weathersit`` más frecuente entre las horas con registro; en empate, el menos severo."""
    m = s.dropna().astype(int).value_counts()
    return float("nan") if m.empty else int(sorted(m.index, key=lambda k: (-m[k], k))[0])


def generar() -> pd.DataFrame:
    """Devuelve la tabla diaria (731 filas) a partir de ``load_data``."""
    df = load_data()
    dia = df.index.normalize()
    cal = df.groupby(dia)[["season", "weekday", "holiday", "workingday"]].first()
    con = df[df["cnt"].notna()]
    gc = con.groupby(con.index.normalize())
    out = pd.DataFrame(index=cal.index)
    out.index.name = "fecha"
    out["anio"] = out.index.year
    out["mes"] = out.index.month
    out["estacion"] = cal["season"].map(ESTACIONES)
    out["dia_semana"] = cal["weekday"].map(DIAS)
    out["tipo_dia"] = [_tipo_dia(h, w) for h, w in zip(cal["holiday"], cal["workingday"])]
    for destino, col in (("total", "cnt"), ("casual", "casual"), ("registered", "registered")):
        out[destino] = gc[col].sum().reindex(out.index).fillna(0).astype(int)
    out["pct_casual"] = (100 * out["casual"] / out["total"]).round(2)
    out["horas_registro"] = gc["cnt"].count().reindex(out.index).fillna(0).astype(int)
    out["clima"] = gc["weathersit"].apply(_clima_predominante).reindex(out.index).astype("Int64")
    t = gc["temp"].agg(["mean", "min", "max"]) * ESCALAS["temp"]
    out["temp_media"], out["temp_min"], out["temp_max"] = t["mean"], t["min"], t["max"]
    out["hum_media"] = gc["hum"].mean() * ESCALAS["hum"]
    out["viento_medio"] = gc["windspeed"].mean() * ESCALAS["windspeed"]
    curva = df["cnt"].groupby([dia, df.index.hour]).first().unstack()
    curva.columns = COLS_HORA
    out = out.join(curva)
    num = [c for c in ("temp_media", "temp_min", "temp_max", "hum_media", "viento_medio")]
    out[num] = out[num].round(2)
    return out.reset_index()


def main() -> None:
    tabla = generar()
    raw = pd.read_csv(RAIZ / "data" / "raw" / "hour.csv")
    assert len(tabla) == 731, f"se esperaban 731 días, hay {len(tabla)}"
    assert tabla["total"].sum() == raw["cnt"].sum() and tabla["casual"].sum() == raw["casual"].sum()
    assert tabla["registered"].sum() == raw["registered"].sum() and tabla["horas_registro"].sum() == len(raw)
    assert (tabla["tipo_dia"] == "feriado").sum() == 21
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(SALIDA, index=False, date_format="%Y-%m-%d")
    print(f"{SALIDA.relative_to(RAIZ)}: {len(tabla)} días, {len(tabla.columns)} columnas, {SALIDA.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
