"""Registra en MLflow el ensamble elegido en S6-T5 (ficha 30) desde su OOF.

Lee ``reports/oof/ensamble.csv`` y ``reports/parte2/S6-T5_params.json`` (los genera ``notebooks/11_deep_learning.ipynb``,
sección «Ensamble») y crea una ejecución en ``parte2-validacion`` con los tags de plan_sprints_parte2.md §3.4
(``tarea=S6-T5``, ``ficha=30``, ``modelo=ensamble``, ``protocolo=get_cv(gap=24)``) y el OOF como artefacto.
No reentrena nada: las métricas salen del OOF (``metricas_oof``).

Uso (desde la raíz o desde ``notebooks/``):
    python scripts/registrar_S6_T5.py --dry-run   # muestra lo que se registraría, sin tocar MLflow
    python scripts/registrar_S6_T5.py             # registra (ejecutar una vez, en el repo principal)
"""
import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from config.config import CONFIG
from src.evaluate import DIR_OOF, cargar_oof, metricas_oof

RUTA_PARAMS = CONFIG["dir_reports"] / "parte2" / "S6-T5_params.json"
GAP = CONFIG["lgbm"]["gap_con_lags"]


def preparar(cfg: dict) -> dict:
    """Arma los argumentos de ``registrar_ejecucion`` para el ensamble elegido, sin llamar a MLflow."""
    oof = cargar_oof("ensamble")
    pf = metricas_oof(oof)
    el = cfg["elegido"]
    params = {"candidato": el["candidato"], "componentes": ",".join(el["componentes"]), "tipo_pesos": el["tipo_pesos"],
              "pesos": json.dumps(el["pesos"]), "combinacion": cfg["combinacion"], "criterio_escalonado": cfg["criterio"]["escalonada"],
              "bootstrap": json.dumps({k: cfg["bootstrap"][k] for k in ("replicas", "semilla", "unidad")}),
              "bootstrap_vs_lgbm": json.dumps(cfg["bootstrap"]["resultados"][f"{el['candidato']} - lgbm"]),
              "bootstrap_vs_lgbm_semillas": json.dumps(cfg["bootstrap"]["resultados"][f"{el['candidato']} - lgbm_semillas"])}
    return {
        "nombre": "ensamble",
        "experimento": "parte2-validacion",
        "tags": {"tarea": "S6-T5", "ficha": "30", "modelo": "ensamble", "protocolo": f"get_cv(gap={GAP})"},
        "params": params,
        "por_fold": pf,
        "artefactos": [DIR_OOF / "ensamble.csv"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="solo muestra lo que se registraría (no toca MLflow)")
    args = ap.parse_args()

    cfg = json.loads(RUTA_PARAMS.read_text(encoding="utf-8"))
    r = preparar(cfg)

    if args.dry_run:
        pf = r["por_fold"]
        print(f"[dry-run] {r['experimento']} / {r['nombre']}")
        print(f"  tags: {r['tags']}  (+ datos_sha256 y git_commit automáticos)")
        print(f"  RMSLE {pf['rmsle'].mean():.4f} ± {pf['rmsle'].std(ddof=1):.4f} | por fold {pf['rmsle'].round(4).tolist()}")
        print(f"  params ({len(r['params'])}): {json.dumps(r['params'], ensure_ascii=False)[:400]}")
        print(f"  artefactos: {[str(a.relative_to(RAIZ)) for a in r['artefactos']]}")
        print("[dry-run] no se registró nada.")
        return

    from src.tracking import registrar_ejecucion  # import aquí: el dry-run no necesita MLflow

    run_id = registrar_ejecucion(**r)
    print(f"ensamble: RMSLE {r['por_fold']['rmsle'].mean():.4f} | run_id {run_id}")


if __name__ == "__main__":
    main()
