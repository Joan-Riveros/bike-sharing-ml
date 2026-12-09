"""Genera el OOF del LightGBM final de la Parte I y lo adjunta a su ejecución de referencia (S5-T3).

Escribe ``reports/oof/lgbm.csv`` (contrato de plan_sprints_parte2.md §3.3), verifica que reproduce
0.3732 ± 0.0566 y los 5 folds de la ficha 21, y adjunta el archivo a la ejecución ``lgbm_final_parte1``
de ``parte2-validacion`` (la busca por nombre). No crea ejecuciones nuevas.
Uso (desde la raíz o desde ``notebooks/``): ``python scripts/generar_oof_referencia.py``
"""
import sys
import warnings
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np

from registrar_referencia_parte1 import preparar_referencia
from src.evaluate import predicciones_oof, guardar_oof, metricas_oof
from src.tracking import buscar_ejecucion, adjuntar_artefacto

FOLDS_FICHA_21 = [0.3902, 0.4311, 0.4117, 0.3412, 0.2916]


def main() -> None:
    pipe, X_tr, y_tr = preparar_referencia()
    oof = predicciones_oof(pipe, X_tr, y_tr, modelo="lgbm")
    pf = metricas_oof(oof)
    media, std = pf["rmsle"].mean(), pf["rmsle"].std(ddof=1)
    assert abs(media - 0.3732) < 6e-4 and abs(std - 0.0566) < 6e-4, f"no coincide con la ficha 21: {media:.4f} ± {std:.4f}"
    assert np.allclose(pf["rmsle"].round(4), FOLDS_FICHA_21, atol=6e-4), pf["rmsle"].round(4).tolist()
    ruta = guardar_oof(oof, X_tr, y_tr)
    run_id = buscar_ejecucion("lgbm_final_parte1", "parte2-validacion")
    adjuntar_artefacto(run_id, ruta)
    print(f"{ruta.name}: {len(oof)} filas | RMSLE {media:.4f} ± {std:.4f} | por fold {pf['rmsle'].round(4).tolist()} | run_id {run_id}")


if __name__ == "__main__":
    main()
