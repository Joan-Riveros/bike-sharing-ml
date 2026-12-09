"""Baseline de sanidad de los datos secuenciales (S6-T1): perfil medio por ``hr_workingday`` de los días de train.

Para cada fold: predicción = media (en log1p) por ``hr_workingday`` de los días de train del fold, convertida con
``a_oof``. El OOF se guarda solo en un archivo temporal fuera del repo y se imprime el RMSLE por fold
(debe ser parecido al baseline de la Parte I, ~0.6).

    python scripts/sanidad_dl_datos.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import load_data, separar_xy, temporal_split
from src.dl import datos as dd
from src.evaluate import metricas_oof, validar_oof


def main():
    X, y = separar_xy(temporal_split(load_data())[0])
    tabla = dd.tabla_horaria()
    partes = []
    for k in range(1, 6):
        dias_tr, dias_val = dd.dias_fold(X, y, k)
        esc = dd.EscaladorFold().fit(dias_tr, tabla)
        t_tr, _ = dd.muestras(dias_tr, esc, tabla)
        # perfil medio en log por hr_workingday (índice 0-47), solo con horas observadas de los días de train
        idx = t_tr["fut_cat"][..., dd.CATEGORICAS.index("hr_workingday")].numpy()
        m = t_tr["y_mask"].numpy().astype(bool)
        perfil = np.array([t_tr["y"].numpy()[(idx == c) & m].mean() for c in range(48)])
        t_val, _ = dd.muestras(dias_val, esc, tabla)
        idx_val = t_val["fut_cat"][..., dd.CATEGORICAS.index("hr_workingday")].numpy()
        partes.append(dd.a_oof(perfil[idx_val], dias_val, k, X, y, "perfil_hr_workingday"))
        print(f"fold {k}: {len(dias_tr)} dias train, {len(dias_val)} dias val "
              f"({dias_val[0].date()} a {dias_val[-1].date()})")
    oof = pd.concat(partes, ignore_index=True)
    validar_oof(oof, X, y)
    ruta = Path(tempfile.gettempdir()) / "sanidad_dl_perfil_hr_workingday.csv"
    oof.to_csv(ruta, index=False)
    met = metricas_oof(oof)
    print(met[["fold", "n_val", "rmsle", "rmse", "mae"]].round(4).to_string(index=False))
    print(f"RMSLE medio {met['rmsle'].mean():.4f} +- {met['rmsle'].std(ddof=1):.4f}  (OOF temporal: {ruta})")


if __name__ == "__main__":
    main()
