## Ficha 26 — Retuning de LightGBM con lags (Optuna) (borrador, S5-T5)
```text
Tema:            Búsqueda de hiperparámetros con Optuna sobre el pipeline con lags 24/168/336 (y su combinación con 5 semillas)
Responsable:     Joan
Por qué se probó: los parámetros actuales (ficha 4) se buscaron en el Sprint 2 sin lags y con gap=0; ahora el modelo usa lags y gap=24, así que pueden no ser los mejores.
Qué se hizo:     notebooks/10_tracking_y_mejoras.ipynb. Optuna TPESampler(seed=42), 60 pruebas (tardaron unos 4 min (3.9 en la ejecución final), no hubo que reducirlas), objetivo = RMSLE medio de get_cv(gap=24) con los tres lags.
                 Espacio: n_estimators 300-1500, learning_rate 0.01-0.1 (log), num_leaves 15-127, min_child_samples 10-150, colsample_bytree 0.5-1.0, subsample 0.6-1.0 con subsample_freq=1,
                 reg_lambda 1e-3-10 (log), reg_alpha 1e-3-10 (log). Historial en reports/parte2/S5-T5_optuna.csv; parámetros en reports/parte2/S5-T5_params.json.
                 (C) lgbm_optuna: mejores parámetros, una sola semilla (42). (D) lgbm_optuna_semillas: los mismos parámetros con el promedio de 5 semillas (1..5).
                 AVISO DE OPTIMISMO: la búsqueda y la evaluación usan los mismos 5 folds (y esos folds ya sirvieron para elegir los parámetros anteriores). El 0.3661 es el mínimo de 60 pruebas ruidosas.
Resultado:       Mejores parámetros: n_estimators=537, learning_rate=0.0606, num_leaves=21, min_child_samples=116, colsample_bytree=0.631, subsample=0.928 (freq 1), reg_lambda=6.50, reg_alpha=0.0063.
                 RMSLE por fold (f1..f5) y media ± std
                 lgbm (base)            0.3902 0.4311 0.4117 0.3412 0.2916 | 0.3732 ± 0.0566
                 lgbm_optuna            0.3812 0.4289 0.4009 0.3374 0.2821 | 0.3661 ± 0.0576  (mejora +0.0071, 0 folds peores; IC95 [-0.0103, -0.0036])
                 lgbm_optuna_semillas   0.3817 0.4285 0.4096 0.3366 0.2801 | 0.3673 ± 0.0597  (mejora +0.0059, 0 folds peores; IC95 [-0.0091, -0.0030])
                 (lgbm_semillas de la ficha 25: 0.3684, +0.0048.)
                 run_id: [completar tras ejecutar scripts/registrar_S5_T5.py] (lgbm_optuna) y [completar] (lgbm_optuna_semillas); OOF en reports/oof/.
Decisión:        Ambos CUMPLEN la regla de adopción. El retuning aporta unas 0.002 más que las semillas solas, pero ese margen es del orden del optimismo de buscar y evaluar en los mismos folds,
                 y combinar semillas con los parámetros nuevos no suma (0.3673 frente a 0.3661, el promedio no ayuda cuando ya hay subsample alto y regularización fuerte).
                 Propuesta: DOCUMENTAR y mantener lgbm_semillas como «LightGBM v2» más conservador; lgbm_optuna / lgbm_optuna_semillas quedan como alternativas para S8-T1.
                 No se cambia CONFIG ni el modelo final. Hipótesis: la regularización más fuerte (reg_lambda, menos hojas, min_child_samples alto) ayuda en los folds con pocos datos (f1, f5).
Fuente consultada: documentación de Optuna (TPESampler) y de LightGBM. Sin otra fuente externa.
```
