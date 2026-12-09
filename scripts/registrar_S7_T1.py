"""Registra en MLflow las ejecuciones de días análogos de S7-T1 (ficha 32). No reentrena nada.

Lee ``reports/parte2/S7-T1_params.json`` (lo genera ``scripts/generar_oof_analogos.py``) y crea una ejecución por modelo
(``analogos_calendario``, ``analogos_autoencoder`` y ``lgbm_sin_lags``) en ``parte2-validacion``, con sus métricas por fold
y el OOF como artefacto.

Uso (desde la raíz o desde ``notebooks/``):
    python scripts/registrar_S7_T1.py --dry-run   # muestra lo que se registraría, sin tocar MLflow
    python scripts/registrar_S7_T1.py             # registra (ejecutar una vez, en el repo principal)
"""
import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from config.config import CONFIG

RUTA_PARAMS = CONFIG["dir_reports"] / "parte2" / "S7-T1_params.json"
MODELOS = ("analogos_calendario", "analogos_autoencoder", "lgbm_sin_lags")


def preparar(res: dict, modelo: str) -> dict:
    """Argumentos de ``registrar_ejecucion`` para un modelo (sin llamar a MLflow). Las métricas llevan el RMSLE por fold."""
    m = res[modelo]
    metricas = {"rmsle_media": m["media"], "rmsle_std": m["std"]}
    metricas.update({f"rmsle_fold_{i}": v for i, v in enumerate(m["folds"], start=1)})
    params = dict(res["params"]) if modelo.startswith("analogos") else {"modelo": "LightGBM de la Parte I sin lags", "protocolo": "get_cv(gap=24)"}
    params = {k: (",".join(v) if isinstance(v, list) else v) for k, v in params.items()}
    return {"nombre": modelo, "experimento": "parte2-validacion",
            "tags": {"tarea": "S7-T1", "ficha": "32", "modelo": modelo, "protocolo": "get_cv(gap=24)"},
            "params": params, "metricas": metricas, "artefactos": [CONFIG["dir_reports"] / "oof" / f"{modelo}.csv"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="solo muestra lo que se registraría (no toca MLflow)")
    args = ap.parse_args()
    res = json.loads(RUTA_PARAMS.read_text(encoding="utf-8"))
    ejecuciones = [preparar(res, m) for m in MODELOS]
    if args.dry_run:
        for r in ejecuciones:
            print(f"[dry-run] {r['experimento']} / {r['nombre']}")
            print(f"  tags: {r['tags']}  (+ datos_sha256 y git_commit automáticos)")
            print(f"  params: {json.dumps(r['params'], ensure_ascii=False)}")
            print("  métricas: " + ", ".join(f"{k}={v:.4f}" for k, v in r["metricas"].items()))
            for a in r["artefactos"]:
                print(f"  artefacto: {a.relative_to(RAIZ)} [{'existe' if a.exists() else 'NO existe'}]")
        print("[dry-run] no se registró nada.")
        return
    from src.tracking import registrar_ejecucion  # import aquí: el dry-run no necesita MLflow
    for r in ejecuciones:
        print(f"{r['nombre']}: run_id {registrar_ejecucion(**r)}")


if __name__ == "__main__":
    main()
