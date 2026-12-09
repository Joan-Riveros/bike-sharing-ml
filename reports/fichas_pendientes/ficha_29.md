## Ficha 29 — Chronos-2 sin reentrenar (borrador S6-T4; el PO la incorpora a `reports/decisiones.md`)
```text
Tema:            Chronos-2 (amazon/chronos-2, transformer preentrenado) como benchmark sin reentrenar, con clima y calendario como covariables futuras
Responsable:     (agente S6-T4; revisar por el PO)
Por qué se probó: plan Parte II §1 y S6-T4: un modelo de series de tiempo fundacional, sin ajuste, da una referencia de «qué tanto se logra sin entrenar con nuestros datos» frente a LightGBM y a las redes.
Qué se hizo:     notebooks/12_chronos.ipynb (ejecutado, CPU, chronos-forecasting 3.0.0, torch 2.15.0+cpu). Protocolo get_cv(gap=24) sobre las 13 003 horas de train; filas = src.evaluate.filas_validacion (7 300).
                 Alineación: los folds (1 460 h) no son múltiplo de 24, así que se agrupan las horas por fecha (305 fechas únicas), se emite un pronóstico a las 00:00 de cada fecha con 24 pasos y se conservan solo las horas del fold
                 (una fecha repartida entre dos folds se pronostica una vez). El contexto es solo demanda observada anterior a las 00:00 (assert de no fuga); las 165 horas sin registro entran como NaN en el target (Chronos-2 lo admite, no se interpola).
                 API: Chronos2Pipeline.predict_df(df, future_df, prediction_length=24, quantile_levels=[0.5], batch_size=256); una serie por fecha (cross_learning=False), lotes de 20 fechas.
                 Covariables pasadas y futuras conocidas: temp, atemp, hum, windspeed, weathersit, hr, weekday, workingday, holiday; el clima de las horas sin registro se interpola en el tiempo como src/servicio.py datos_dia (clima real como «pronóstico», igual que el resto del protocolo).
                 Predicción puntual = cuantil 0.5 recortado a >= 0. Variantes: chronos2 (1 008 h, con cov.), chronos2_sin_cov (1 008 h), chronos2_ctx336 (336 h, con cov.).
                 Bootstrap por días: 2 000 réplicas, semilla 42, sobre las 7 300 filas. Configuración en reports/parte2/S6-T4_params.json; OOF en reports/oof/<variante>.csv (validar_oof OK).
Resultado:       RMSLE por fold (f1..f5) y media ± std | vs LightGBM (mejora = lgbm − variante) | folds peor | regla | bootstrap (variante − lgbm, IC95%)
                 lgbm (referencia)   0.3902 0.4311 0.4117 0.3412 0.2916 | 0.3732 ± 0.0566
                 chronos2            0.4557 0.4669 0.4777 0.4701 0.4136 | 0.4568 ± 0.0254 | −0.0836 | 5 | NO cumple | +0.0808 [+0.0574, +0.1029]
                 chronos2_sin_cov    0.5355 0.5354 0.4966 0.4952 0.3945 | 0.4914 ± 0.0577 | −0.1183 | 5 | NO cumple | +0.1176 [+0.0835, +0.1520]
                 chronos2_ctx336     0.5217 0.5253 0.5111 0.4971 0.4118 | 0.4934 ± 0.0469 | −0.1202 | 5 | NO cumple | +0.1186 [+0.0911, +0.1464]
                 Aporte de las covariables: sin_cov − chronos2 = +0.0368 [+0.0139, +0.0618] (el clima y el calendario ayudan). Contexto 336 h − 1 008 h = +0.0378 [+0.0204, +0.0558] (el contexto largo ayuda).
                 RMSE / MAE medios (chronos2 vs lgbm): 51.0 / 30.6 vs 60.7 / 38.5 (mejor en bicis absolutas), pero peor en RMSLE: sobreestima de madrugada (0-5 h: RMSLE 0.674 vs 0.441; sesgo log +0.35); de 17 h en adelante iguala o supera a LightGBM (0.344 vs 0.356 y 0.341 vs 0.352).
                 Ensamble solo diagnóstico (promedio en escala log de lgbm y chronos2, sin pesos): 0.3696 0.4002 0.3629 0.3571 0.2968 | 0.3573 ± 0.0377 | mejora +0.0158 | peor en 2 folds (f4, f5) | no cumple la regla estricta | −0.0177 [−0.0301, −0.0054]; correlación de errores log 0.589.
                 Tiempo de inferencia en CPU (Intel, 24 hilos de torch, sin GPU): chronos2 138 s para 305 fechas en lotes (0.45 s por día), latencia de una consulta aislada 0.42 s; sin_cov 0.04 s/día (0.09 s aislada); ctx336 0.16 s/día (0.19 s aislada); carga del modelo 1.3 s con la caché caliente; pesos de 456 MB.
Decisión:        DESCARTAR Chronos-2 como modelo del sistema: peor que LightGBM en los 5 folds (regla: no cumple). Se conserva como benchmark del informe («un modelo fundacional sin reentrenar no alcanza al modelo entrenado») y las 3 variantes quedan registradas.
                 PROPUESTA para S6-T5 (decide el PO): evaluar chronos2 como miembro del ensamble log junto a lgbm/lgbm v2/GRU: aporta diversidad (error correlacionado 0.59) y baja la media 0.016, aunque con el promedio simple queda peor en 2 folds (f4, f5) y no cumple la regla estricta; no ajustar pesos sobre estos OOF.
                 Para el Space: es viable en CPU (<0.5 s por consulta) pero exige torch + chronos-forecasting en requirements-space.txt y ~456 MB de pesos; el beneficio no lo justifica salvo que S6-T5 lo adopte en el ensamble.
                 Atención: clima observado como pronóstico (favorece a los modelos con covariables); folds ya muy usados (optimismo, aplica por igual a lgbm); la API de covariables de chronos-forecasting 3.0.0 funcionó sin errores, no hizo falta alternativa; weathersit/hr/weekday se pasan como numéricas.
Fuente consultada: Ansari et al. 2025, «Chronos-2: From Univariate to Universal Forecasting» (documentación e instalación de chronos-forecasting 3.0.0, docstrings de Chronos2Pipeline.predict_df). Plan Parte II §2.1, §3.3.
```
Registro MLflow: pendiente; el PO ejecuta `python scripts/registrar_S6_T4.py` en el repo principal y anota aquí los `run_id` (experimento `parte2-validacion`, tags `tarea=S6-T4`, `ficha=29`).
