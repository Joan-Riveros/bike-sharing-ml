"""Registra en MLflow la ejecución de embeddings del día de S6-T6 (ficha 31).

Lee ``reports/parte2/S6-T6_resumen.json`` (lo genera ``notebooks/13_embeddings.ipynb``) y crea UNA ejecución
``embeddings_dia`` en ``parte2-validacion`` con los tags de plan_sprints_parte2.md §3.4, las métricas resumen (siluetas por
representación y RMSLE de la métrica proxy de días análogos) y como artefactos el CSV de embeddings y el ``.pt`` de la GRU.
No reentrena nada.

Uso (desde la raíz o desde ``notebooks/``):
    python scripts/registrar_S6_T6.py --dry-run   # muestra lo que se registraría, sin tocar MLflow
    python scripts/registrar_S6_T6.py             # registra (ejecutar una vez, en el repo principal)
"""
import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from config.config import CONFIG

RUTA_RESUMEN = CONFIG["dir_reports"] / "parte2" / "S6-T6_resumen.json"
RUTA_CSV = CONFIG["dir_reports"] / "parte2" / "embeddings_dia.csv"
RUTA_PT = CONFIG["dir_models"] / "dl" / "gru_embeddings.pt"


def preparar(resumen: dict) -> dict:
    """Arma los argumentos de ``registrar_ejecucion`` sin llamar a MLflow."""
    metricas = {}
    for rep, v in resumen["silueta_mejor_k"].items():
        metricas[f"silueta_{rep}"] = v["silueta"]
        metricas[f"k_silueta_{rep}"] = v["k"]
    for rep, v in resumen["proxy_rmsle"].items():
        metricas[f"proxy_rmsle_{rep}"] = v
    metricas["silueta_parte1"] = resumen["silueta_parte1"]
    params = {k: v for k, v in resumen["params"].items()}
    params["representacion_elegida"] = resumen["representacion_elegida"]
    params["dias_proxy"] = resumen["dias_proxy"]
    return {
        "nombre": "embeddings_dia",
        "experimento": "parte2-validacion",
        "tags": {"tarea": "S6-T6", "ficha": "31", "modelo": "gru_con_yr",
                 "protocolo": "entrenado con train hasta 2012-06-30"},
        "params": params,
        "metricas": metricas,
        "artefactos": [RUTA_CSV, RUTA_PT],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="solo muestra lo que se registraría (no toca MLflow)")
    args = ap.parse_args()

    resumen = json.loads(RUTA_RESUMEN.read_text(encoding="utf-8"))
    r = preparar(resumen)

    if args.dry_run:
        print(f"[dry-run] {r['experimento']} / {r['nombre']}")
        print(f"  tags: {r['tags']}  (+ datos_sha256 y git_commit automáticos)")
        print(f"  params ({len(r['params'])}): {json.dumps(r['params'], ensure_ascii=False)[:400]}")
        print("  métricas:")
        for k, v in r["metricas"].items():
            print(f"    {k}: {v:.4f}")
        for a in r["artefactos"]:
            estado = "existe" if a.exists() else "NO existe (se genera con el notebook 13 / entrenar_gru_completa)"
            print(f"  artefacto: {a.relative_to(RAIZ)} [{estado}]")
        print("[dry-run] no se registró nada.")
        return

    from src.tracking import registrar_ejecucion  # import aquí: el dry-run no necesita MLflow

    run_id = registrar_ejecucion(**r)
    print(f"{r['nombre']}: representación {resumen['representacion_elegida']} | run_id {run_id}")


if __name__ == "__main__":
    main()
