"""Registra en MLflow la simulación de monitoreo de S7-T3 (lo ejecuta el PO en el repositorio principal).

Lee las salidas de ``reports/monitoreo/`` (generadas por ``notebooks/15_monitoreo.ipynb``) y crea una ejecución en el
experimento ``parte2-produccion`` (nombre ``monitoreo_simulado``) con las métricas resumen y los CSV como artefactos.

    python scripts/registrar_S7_T3.py --dry-run     # muestra lo que registraría, sin tocar MLflow
    python scripts/registrar_S7_T3.py               # registra y devuelve el run_id (citarlo en la ficha 33)

El test se usa solo para simular operación (plan §2.3): estas cifras no eligen ningún modelo.
"""
import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import pandas as pd

DIR_MON = RAIZ / "reports" / "monitoreo"
CSV = ["diario.csv", "alarmas.csv", "politica_mensual.csv", "umbrales.csv"]


def resumen() -> tuple:
    """Devuelve ``(params, metricas)`` calculados desde los CSV de ``reports/monitoreo/``."""
    faltan = [c for c in CSV if not (DIR_MON / c).exists()]
    if faltan:
        sys.exit(f"Faltan {faltan} en {DIR_MON}. Se generan ejecutando notebooks/15_monitoreo.ipynb.")
    diario = pd.read_csv(DIR_MON / "diario.csv")
    alarmas = pd.read_csv(DIR_MON / "alarmas.csv")
    politica = pd.read_csv(DIR_MON / "politica_mensual.csv")
    umbrales = pd.read_csv(DIR_MON / "umbrales.csv").set_index("regla")
    glob = politica[politica["mes"] == "global"].iloc[0]
    n = diario["horas_registro"].sum()
    metricas = {"rmsle_global_replay": float(((diario["rmsle"] ** 2 * diario["horas_registro"]).sum() / n) ** 0.5),
                "dias_simulados": float(len(diario)),
                "rmsle_global_sin_reentrenar": float(glob["rmsle_sin"]), "rmsle_global_reentrenando": float(glob["rmsle_con"]),
                "mejora_reentrenamiento_mensual_pct": float(glob["mejora_pct"])}
    for regla in ("inicial", "propuesta"):
        ev = alarmas[alarmas["regla"] == regla]
        metricas[f"dias_alarma_error_{regla}"] = float(ev.loc[ev["tipo"] == "error_rmsle", "dias"].sum())
        metricas[f"dias_alarma_psi_{regla}"] = float(ev.loc[ev["tipo"] == "psi_demanda", "dias"].sum())
        metricas[f"eventos_error_{regla}"] = float((ev["tipo"] == "error_rmsle").sum())
    params = {"ventana_psi_dias": 14, "reentrenamiento": "mensual, ago-dic 2012",
              **{f"{regla}_{k}": v for regla, fila in umbrales.iterrows() for k, v in fila.items()}}
    return params, metricas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="no toca MLflow: solo muestra lo que registraría")
    a = ap.parse_args()
    params, metricas = resumen()
    tags = {"tarea": "S7-T3", "ficha": "33", "modelo": "lgbm", "protocolo": "replay diario del test"}
    print("experimento: parte2-produccion | ejecución: monitoreo_simulado")
    print("tags:", tags)
    print("params:", params)
    for k, v in metricas.items():
        print(f"  {k}: {v:.4f}")
    print("artefactos:", [str((DIR_MON / c).relative_to(RAIZ)) for c in CSV])
    if a.dry_run:
        print("--dry-run: no se registró nada.")
        return
    from src.tracking import registrar_ejecucion
    run_id = registrar_ejecucion(nombre="monitoreo_simulado", experimento="parte2-produccion", tags=tags, params=params,
                                 metricas=metricas, artefactos=[DIR_MON / c for c in CSV])
    print(f"run_id: {run_id}")


if __name__ == "__main__":
    main()
