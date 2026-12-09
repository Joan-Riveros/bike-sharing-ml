## Ficha 25 — Ensamble de semillas de LightGBM y ensamble con XGBoost (borrador, S5-T5)
```text
Tema:            Reducir la varianza de LightGBM: promedio de 5 semillas y promedio con XGBoost
Responsable:     Joan
Por qué se probó: plan Parte II §1 (resultados previos): lo que mejoró en la prueba rápida del 09/12/2026 fue promediar modelos distintos. Se formaliza con el contrato OOF.
Qué se hizo:     notebooks/10_tracking_y_mejoras.ipynb. Protocolo ficha 21: get_cv(gap=24) sobre train, lags 24/168/336, objetivo log1p, mismas 7 300 filas de validación (contrato OOF).
                 (A) lgbm_semillas: promedio en escala log de 5 LightGBM (params_base + params_tuneados) con random_state 1..5, subsample=0.8, subsample_freq=1.
                 (B) lgbm_xgb: promedio en escala log de LightGBM base y XGBRegressor(n_estimators=800, learning_rate=0.03, max_depth=7, subsample=0.8, colsample_bytree=0.8,
                 min_child_weight=5, random_state=42), mismo preprocesador y lags. (XGBoost con n_jobs=4 en vez de -1 por contención de CPU; no cambia el resultado.)
                 Comparación contra reports/oof/lgbm.csv; bootstrap por bloques de días (2 000 réplicas, semilla 42, remuestreo de días dentro de cada fold, estadístico = diferencia de la media de los 5 RMSLE).
Resultado:       RMSLE por fold (f1..f5) y media ± std
                 lgbm (base)     0.3902 0.4311 0.4117 0.3412 0.2916 | 0.3732 ± 0.0566
                 lgbm_semillas   0.3851 0.4287 0.4037 0.3372 0.2873 | 0.3684 ± 0.0564  (mejora +0.0048, 0 folds peores; IC95 de la diferencia [-0.0069, -0.0027])
                 lgbm_xgb        0.3843 0.4296 0.4119 0.3392 0.2902 | 0.3710 ± 0.0566  (mejora +0.0021, 1 fold peor (f3, -0.0002); IC95 [-0.0046, +0.0003], incluye el 0)
                 Reproducen la prueba rápida del plan (0.3684 y 0.3710).
                 run_id: [completar tras ejecutar scripts/registrar_S5_T5.py] (lgbm_semillas) y [completar] (lgbm_xgb); OOF en reports/oof/.
Decisión:        lgbm_semillas CUMPLE la regla de adopción con holgura (mejora en los 5 folds, IC95 excluye el 0): candidato a «LightGBM v2» (propuesta; decide S8-T1).
                 lgbm_xgb cumple la regla por muy poco (mejora 0.0021 frente al mínimo 0.002, y un fold peor) y su IC95 incluye el 0: no es evidencia sólida; sirve como componente del ensamble final (S6-T5).
                 Hipótesis: la ganancia es reducción de varianza (el modelo es sensible a la muestra y a la semilla), no un mejor ajuste; los folds ya se usaron mucho, la cifra es algo optimista.
Fuente consultada: plan Parte II §1 y §3.3; documentación de LightGBM (bagging) y XGBoost. Sin otra fuente externa.
```
