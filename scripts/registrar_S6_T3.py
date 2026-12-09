"""Registra en MLflow las variantes de la TCN de S6-T3 (ficha 28) desde sus OOF.

Lee ``reports/oof/<variante>.csv`` y ``reports/parte2/S6-T3_params.json`` (los genera ``notebooks/11_deep_learning.ipynb``)
y crea una ejecución por variante en ``parte2-validacion`` con los tags de plan_sprints_parte2.md §3.4
(``tarea=S6-T3``, ``ficha=28``, ``modelo``, ``protocolo=get_cv(gap=24)``) y el OOF como artefacto.
No reentrena nada: las métricas salen del OOF (``metricas_oof``, mismo formato que ``por_fold`` de ``validar_temporal``).

Uso (desde la raíz o desde ``notebooks/``):
    python scripts/registrar_S6_T2.py --dry-run   # muestra lo que se registraría, sin tocar MLflow
    python scripts/registrar_S6_T2.py             # registra (ejecutar una vez, en el repo principal)
"""
import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from config.config import CONFIG
from src.evaluate import DIR_OOF, cargar_oof, metricas_oof

RUTA_PARAMS = CONFIG["dir_reports"] / "parte2" / "S6-T3_params.json"
GAP = CONFIG["lgbm"]["gap_con_lags"]


def preparar(variante: str, cfg: dict) -> dict:
    """Arma los argumentos de ``registrar_ejecucion`` para una variante, sin llamar a MLflow."""
    oof = cargar_oof(variante)
    pf = metricas_oof(oof)
    comun = {k: v for k, v in cfg["comun"].items() if k != "bootstrap"}
    var = cfg["variantes"][variante]
    params = {**comun, **{k: v for k, v in var.items() if k not in ("rmsle_media", "rmsle_semillas_sueltas", "latencia_1dia_ms")}}
    params["semillas"] = ",".join(str(s) for s in var["semillas"])
    params["rmsle_semillas_sueltas"] = json.dumps(var["rmsle_semillas_sueltas"])
    params["latencia_1dia_ms"] = json.dumps(var["latencia_1dia_ms"])
    return {
        "nombre": variante,
        "experimento": "parte2-validacion",
        "tags": {"tarea": "S6-T3", "ficha": "28", "modelo": variante, "protocolo": f"get_cv(gap={GAP})"},
        "params": params,
        "por_fold": pf,
        "artefactos": [DIR_OOF / f"{variante}.csv"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="solo muestra lo que se registraría (no toca MLflow)")
    args = ap.parse_args()

    cfg = json.loads(RUTA_PARAMS.read_text(encoding="utf-8"))
    registros = [preparar(v, cfg) for v in cfg["variantes"]]

    if args.dry_run:
        for r in registros:
            pf = r["por_fold"]
            print(f"[dry-run] {r['experimento']} / {r['nombre']}")
            print(f"  tags: {r['tags']}  (+ datos_sha256 y git_commit automáticos)")
            print(f"  RMSLE {pf['rmsle'].mean():.4f} ± {pf['rmsle'].std(ddof=1):.4f} | por fold {pf['rmsle'].round(4).tolist()}")
            print(f"  params ({len(r['params'])}): {json.dumps(r['params'], ensure_ascii=False)[:300]}...")
            print(f"  artefactos: {[str(a.relative_to(RAIZ)) for a in r['artefactos']]}")
        print("[dry-run] no se registró nada.")
        return

    from src.tracking import registrar_ejecucion  # import aquí: el dry-run no necesita MLflow

    for r in registros:
        run_id = registrar_ejecucion(**r)
        print(f"{r['nombre']}: RMSLE {r['por_fold']['rmsle'].mean():.4f} | run_id {run_id}")


if __name__ == "__main__":
    main()
