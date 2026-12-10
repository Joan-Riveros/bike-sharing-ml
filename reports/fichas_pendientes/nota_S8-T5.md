# S8-T5: verificacion de reproducibilidad desde cero

Fecha: 2026-12-10. Base: `origin/main` en b812452 (PR #34).

## Entorno
- Windows 11, Python 3.13.11 (el mismo del `.venv` principal), venv nuevo en un clon limpio de `https://github.com/Joan-Riveros/bike-sharing-ml.git` fuera del repo.
- Sin GPU. El MLflow del checkout principal se uso solo en lectura (copia de `mlflow.db`; los artefactos se leyeron de `mlruns/` sin modificarlos).

## Pasos y tiempos
| Paso | Resultado | Tiempo |
|---|---|---|
| `git clone` | correcto | 12 s |
| `python -m venv .venv` | correcto | 9 s |
| `pip install -r requirements.txt` (README tal cual) | exit 0, sin errores ni conflictos | 632 s (10.5 min) |
| `python -c "import ... ; print('ok')"` del README | `ok` | 38 s (primer import, torch/chronos) |
| `pytest -m "not slow"` | 259 passed, 1 deselected | 47 s |
| `python scripts/entrenar_evaluacion.py` | `models/lgbm_final.joblib` (1.59 MB, 13 003 filas hasta 2012-06-30) | 4 s |
| `pytest -m slow` / `pytest` completo | 1 passed / 260 passed | 15 s / 35 s |
| Notebook 16 con `nbconvert --execute` (kernel del venv) | correcto | 8 s |
| `python app/app.py` | HTTP 200 en `http://127.0.0.1:7860` a los 3 s; proceso cerrado | 3 s |

## Resultados por punto
1. Instalacion: coincide con lo que dice el README; sin pasos omitidos que bloqueen (ver observaciones).
2. Pruebas rapidas: 259 passed.
3. Cifras desde el run_id (experimento `parte2-test-final`, runs de la ficha 35):

| Modelo | Registrada (informe) | Metrica MLflow | Recalculada del artefacto MLflow | Recalculada de `reports/parte2/S8-T2_predicciones_test.csv` | Diferencia |
|---|---|---|---|---|---|
| Ensamble C (`2a2f44cc...`) | 0.3103 | 0.3103 | 0.310306 | 0.310306 | 0 a 4 decimales; predicciones identicas |
| lgbm_semillas (`99b89a50...`) | 0.3468 | 0.3468 | 0.346839 | 0.346839 | 0; identicas |
| lgbm Parte I (`7168fcc3...`) | 0.3505 | 0.3505 | 0.350455 | 0.350455 | 0; identicas |

   Las predicciones de los artefactos de MLflow y del CSV del repo coinciden elemento a elemento (`np.allclose`). RMSE/MAE/R2 del ensamble en MLflow (57.497 / 35.560 / 0.9315) coinciden con la ficha 35.
   Figura `reports/parte2/figuras/16_tabla_principal.png`: al ejecutar el notebook 16 en el clon, el PNG se regenera byte a byte identico (mismo SHA-256, `git status` limpio).
4. LightGBM de evaluacion entrenado desde el clon: RMSLE de test 0.350455 (4 376 horas) frente a 0.3505 de la Parte I y 0.3504553 de `S8-T2_metricas.json`: coincide; ademas la prueba lenta confirma que las predicciones horarias difieren menos de 1e-6 de `reports/joan/test_predicciones.csv`. No se reentreno GRU, TCN ni Chronos.
5. App: arranca sin errores (HTTP 200) con los modelos generados; se cerro y no quedan procesos.

## Problemas y observaciones
- Instalacion larga (10.5 min, torch y dependencias); no es un error, pero conviene avisarlo.
- Con otro `jupyter` global en el PATH, `python -m jupyter ...` desde el venv lanzo un shim global (error de sintaxis en `jupyter-kernelspec`) y `nbconvert` uso el kernel del Python global. Con el venv activado (Scripts primero en el PATH) usa el kernel correcto y el resultado es el mismo. No afecta a las cifras, pero es un riesgo de reproducibilidad en equipos con Python global.
- mlflow imprime un aviso `mlflow.agent.hint` por stderr al importar (inocuo; se silencia con `MLFLOW_DISABLE_AGENT_HINT=1`). En PowerShell 5.1 ese stderr se ve como `NativeCommandError` aunque el comando termine bien.
- `mlflow.db` y `mlruns/` estan en `.gitignore`: las cifras de MLflow solo se reproducen con el checkout original; en un clon limpio la verificacion se hace con `reports/parte2/S8-T2_predicciones_test.csv` (versionado).
- Las pruebas y el notebook crean en el clon `models/dl`, `models/prod`, `models/lgbm_semillas.joblib` y `models/lgbm_sin_lags.joblib` (ignorados por git); no hizo falta ejecutar `entrenar_componentes.py` para que pasaran las 260 pruebas.

## README
Ajustes hechos (solo texto): tiempos esperados y aviso de activar el entorno antes de ejecutar notebooks (seccion Entorno); como recalcular las cifras de test y regenerar las figuras 16, y que MLflow no esta en el repositorio (seccion Pruebas).
