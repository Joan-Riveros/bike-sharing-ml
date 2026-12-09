"""Registra en MLflow los cuatro candidatos de S5-T5 (notebook 10) en el experimento ``parte2-validacion``.

Lee los OOF de ``reports/oof/<candidato>.csv`` y los parametros de ``reports/parte2/S5-T5_params.json``
(ambos los genera el notebook 10). Ejecutar DESPUES del notebook, en el repo principal:
``python scripts/registrar_S5_T5.py`` (``--dry-run`` solo imprime lo que registraria, sin tocar MLflow).
"""
import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from config.config import CONFIG
from src.evaluate import cargar_oof, metricas_oof, DIR_OOF

GAP = CONFIG["lgbm"]["gap_con_lags"]
RUTA_PARAMS = RAIZ / "reports" / "parte2" / "S5-T5_params.json"
# candidato -> ficha (25: semillas y XGBoost; 26: retuning con Optuna)
CANDIDATOS = {"lgbm_semillas": "25", "lgbm_xgb": "25", "lgbm_optuna": "26", "lgbm_optuna_semillas": "26"}


def params_de(nombre: str, p: dict) -> dict:
    """Aplana los parametros del candidato a un diccionario plano (MLflow los guarda como texto)."""
    comun = {"lags": ",".join(p["lags"]), "log_target": True, "candidato": nombre}
    if nombre == "lgbm_semillas":
        return {**comun, **{f"lgbm_{k}": v for k, v in p["base_params"].items() if k != "random_state"},
                "semillas": ",".join(map(str, p["lgbm_semillas"]["semillas"])),
                "subsample": p["lgbm_semillas"]["subsample"], "subsample_freq": p["lgbm_semillas"]["subsample_freq"],
                "combinacion": "promedio en escala log"}
    if nombre == "lgbm_xgb":
        return {**comun, **{f"lgbm_{k}": v for k, v in p["base_params"].items()},
                **{f"xgb_{k}": v for k, v in p["lgbm_xgb"]["xgb"].items()}, "combinacion": "promedio en escala log"}
    extra = {"semillas": ",".join(map(str, p["lgbm_optuna_semillas"]["semillas"])),
             "combinacion": "promedio en escala log de 5 semillas"} if nombre == "lgbm_optuna_semillas" else {}
    po = p["lgbm_optuna"]
    return {**comun, **{f"lgbm_{k}": v for k, v in po["params"].items()}, **extra,
            "optuna_n_pruebas": po["n_pruebas"], "optuna_sampler": po["sampler"],
            "optuna_mejor_rmsle_busqueda": po["mejor_rmsle_busqueda"]}


def main(dry_run: bool = False) -> None:
    p = json.loads(RUTA_PARAMS.read_text(encoding="utf-8"))
    if not dry_run:
        from src.tracking import registrar_ejecucion
    for nombre, ficha in CANDIDATOS.items():
        por_fold = metricas_oof(cargar_oof(nombre))
        tags = {"tarea": "S5-T5", "ficha": ficha, "modelo": nombre, "protocolo": f"get_cv(gap={GAP})"}
        params = params_de(nombre, p)
        ruta_oof = DIR_OOF / f"{nombre}.csv"
        if dry_run:
            print(f"[dry-run] {nombre} | experimento parte2-validacion | tags {tags}")
            print(f"           RMSLE {por_fold['rmsle'].mean():.4f} +- {por_fold['rmsle'].std(ddof=1):.4f} | "
                  f"folds {por_fold['rmsle'].round(4).tolist()}")
            print(f"           {len(params)} parametros: {json.dumps(params, default=str)[:300]}...")
            print(f"           artefacto: {ruta_oof} (existe: {ruta_oof.exists()})")
            continue
        run_id = registrar_ejecucion(nombre=nombre, experimento="parte2-validacion", tags=tags, params=params,
                                     por_fold=por_fold, artefactos=[ruta_oof])
        print(f"{nombre}: RMSLE {por_fold['rmsle'].mean():.4f} | run_id {run_id}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="imprime lo que registraria sin tocar MLflow")
    main(ap.parse_args().dry_run)
