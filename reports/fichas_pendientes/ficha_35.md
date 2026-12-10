## Ficha 35 — Evaluación final de la Parte II en test (borrador S8-T2; el PO la incorpora a `reports/decisiones.md`)
```text
Tema:            Evaluación única del candidato congelado (ficha 34) en el hold-out jul-dic 2012, frente al LightGBM de la Parte I (0.3505)
Responsable:     Agente de ML (S8-T2); revisión del PO
Fecha:           2026-12-09
Por qué:         Plan Parte II §2.3 y S8-T2: una sola evaluación en test del candidato elegido solo con validación; se reporta junto al 0.3505.
Qué se hizo:     1) Control previo a cualquier métrica del candidato: con models/lgbm_final.joblib y el procedimiento del notebook 07 (lags de la serie real, 4 376 horas con registro)
                    se reprodujo RMSLE 0.3505 | RMSE 69.99 | MAE 43.11 | R2 0.8985 (criterio ±0.0005: cumplido; el camino día por día de servicio.py da las mismas predicciones, diferencia máxima 0).
                 2) Una sola pasada (scripts/predecir_test_S8_T2.py), día por día, historial real anterior a cada día, pronóstico emitido a las 00:00 con el clima observado: lgbm (Parte I), lgbm_semillas y C
                    (lgbm_semillas + chronos2 + tcn, pesos 1/3 en log, componentes entrenados hasta 2012-06-30, respaldo lgbm_sin_lags). Predicciones en reports/parte2/S8-T2_predicciones_test.csv.
                    Todo el análisis (notebooks/16_evaluacion_final_parte2.ipynb, reports/parte2/S8-T2_metricas.json, figuras reports/parte2/figuras/16_*.png) sale de ese archivo.
                 Nada se reentrenó ni se cambió (pesos, semillas, hiperparámetros, respaldo, preprocesamiento).
Resultado (test, 4 376 horas, 184 días):
                 modelo           RMSLE   RMSE    MAE     R2      validación
                 lgbm (Parte I)   0.3505  69.99   43.11   0.8985  0.3732
                 lgbm_semillas    0.3468  71.44   44.25   0.8943  0.3684
                 C (ensamble)     0.3103  57.50   35.56   0.9315  0.3482
                 Bootstrap por días (2 000 réplicas, semilla 42), RMSLE(a) - RMSLE(b), negativo = a mejor:
                    C - lgbm            -0.0401  IC95 [-0.0502, -0.0304]   (validación: -0.0250, IC95 [-0.0358, -0.0172])
                    C - lgbm_semillas   -0.0365  IC95 [-0.0473, -0.0264]
                    lgbm_semillas - lgbm -0.0036 IC95 [-0.0087, +0.0007]   (contiene el cero)
                 C mejora a la Parte I en RMSLE (11.5 %), RMSE (17.9 %), MAE (17.5 %) y R2; es mejor en los 6 meses (jul 0.284/0.333, ago 0.227/0.243, sep 0.267/0.290, oct 0.288/0.308, nov 0.356/0.412, dic 0.406/0.466,
                 C frente a lgbm) y en el 61.8 % de las horas.
Errores (C frente a lgbm):
                 Sesgo: residuo medio en log -0.013 frente a +0.051; predicha/real 0.944 frente a 0.910; horas subestimadas > 20 %: 13.8 % frente a 23.2 %; sobreestimadas > 20 %: 18.8 % frente a 16.4 %.
                 Hora: peores 3:00 (0.515; lgbm 0.457), 2:00 (0.463), 4:00 (0.390); mejores 11:00 (0.196), 13:00, 14:00. C mejora 0:00 a 2:00 y 4:00; empeora a las 3:00.
                 Tipo de día: laboral 0.301 (0.335), fin de semana 0.279 (0.334), feriado 0.612 (0.664; sesgo -0.141 frente a -0.088: sobreestima más).
                 Clima: despejado 0.265 (0.297), nublado 0.329 (0.360), lluvia/nieve 0.544 (0.654; sesgo +0.182 -> -0.042).
                 Peores días de C: 24-dic (1.065), 25-dic (0.899), 26-dic (0.836), 7-nov (0.710), 23-nov (0.710); en el 24 al 26 de diciembre predice 1.9 a 2.3 veces lo real. 9 de 184 días con RMSLE > 0.6.
                 Sandy: 30-oct (11 horas registradas) C predice 1.70 veces lo real (lgbm 1.46, Chronos-2 solo 3.12); el ensamble no mitiga el evento.
Componentes (solo descripción, no para elegir; sin respaldo): tcn solo 0.3036, lgbm_semillas 0.3468, chronos2 solo 0.4389. El TCN solo queda por debajo de C (0.3036 frente a 0.3103); no cambia nada porque la ficha 34 fijó C con
                 validación. Correlación de errores en log: lgbm_semillas-chronos2 0.59, lgbm_semillas-tcn 0.82, chronos2-tcn 0.58.
Respaldo:        0 horas de 4 376 sin ningún lag (lag_24, lag_168, lag_336): lgbm_sin_lags no actuó y no influye en la cifra. 105 horas tienen algún lag faltante (huecos y 29-30 oct).
Conclusión:      C MEJORA a la Parte I en test: RMSLE 0.3103 frente a 0.3505, diferencia -0.0401 con IC95 [-0.0502, -0.0304] por bootstrap de días (no contiene el cero). La ventaja es mayor que la de validación (-0.0250),
                 de modo que la validación no sobreestimó el ensamble. Todos los modelos salen mejor en test que en validación (brecha -0.023 para lgbm, -0.038 para C; el test es de alta demanda y sin el cambio de nivel de ene-mar).
                 lgbm_semillas no se distingue de lgbm en test. El ensamble reduce el sesgo de subestimación y mejora el clima adverso, pero sigue fallando en feriados (en especial 24-26 dic) y en eventos sin precedente (Sandy).
                 La decisión de producción de la ficha 34 NO cambia: la app, el simulador y el monitoreo siguen con LightGBM (Chronos-2 necesita el contexto del dataset y no pronostica 2013; el ensamble pide torch, ~0.5 GB de pesos y ~1 GB de RAM, no caben en Render 512 MB).
Riesgos:         Una sola muestra de seis meses de un año; el IC mide la variación entre días, no entre años. El clima observado hace de pronóstico (favorece a Chronos-2 y a las redes); con pronóstico real el margen sería menor (no medido).
                 La explicación de por qué la brecha de C es mayor que la de lgbm (menos sesgo en verano y otoño) es una hipótesis. El test ya no puede usarse para elegir nada.
Registro:        scripts/registrar_S8_T2.py (experimento parte2-test-final, una ejecución por modelo: ensamble, lgbm_semillas, lgbm; tags tarea=S8-T2, ficha=35, protocolo=test jul-dic 2012 una sola vez; artefacto: predicciones). Pendiente de ejecutar por el PO; citar los run_id aquí.
Reproducir:      python scripts/predecir_test_S8_T2.py (se niega a repetir si el CSV ya existe) y ejecutar notebooks/16_evaluacion_final_parte2.ipynb.
```
