## Ficha 27 — GRU con embeddings de entidad (borrador S6-T2; el PO la incorpora a `reports/decisiones.md`)
```text
Tema:            GRU en PyTorch (embeddings de entidad + codificador GRU del historial de 336 h + MLP por hora) para pronosticar las 24 h del día siguiente
Responsable:     Joan (ejecutado por agente, revisado por el PO)
Por qué se probó: plan Parte II §1 y S6-T2: una red recurrente que lee el historial completo y el clima/calendario futuro es el modelo de deep learning principal; hay que compararlo con LightGBM bajo el mismo protocolo y decir si aporta.
Qué se hizo:     src/dl/modelos.py (GRUDemanda), src/dl/entrenar.py y notebooks/11_deep_learning.ipynb (ejecutado, CPU, torch 2.15.0+cpu). Protocolo get_cv(gap=24), 7 300 filas de validación (contrato OOF, validar_oof OK).
                 Datos (src/dl/datos.py, S6-T1): una muestra por día a las 00:00; historial de 336 h (log1p estandarizado + máscara), clima y categóricas de las 24 h futuras, objetivo log1p de 24 h con máscara de horas faltantes.
                 Arquitectura: embeddings de entidad (dim min(8,(card+1)//2)) de las categóricas de fut_cat + clima (4) -> vector por hora; GRU de 1 capa (hidden 64, dropout 0.1 en la entrada) sobre el historial -> estado h;
                 MLP([h, vector de la hora]) (64 -> 1) para cada una de las 24 horas. 20 279 parámetros. Sesgo de salida iniciado en la media de y de los días de ajuste.
                 Entrenamiento: MSE enmascarada sobre log1p, Adam lr 1e-3, weight_decay 1e-4, batch 32, máximo 200 épocas, paciencia 15 con el último 10 % cronológico de los días de train del fold (nunca el fold de validación),
                 se restaura el mejor estado, escalador ajustado con los días de ajuste (train sin ese 10 %). Semillas 1, 2, 3 en torch, numpy y random; las 3 se promedian en escala log. Misma semilla -> mismo resultado (se comprobó reproduciendo el fold 1).
                 Variantes (3, 5 folds x 3 semillas cada una): gru (sin el embedding de yr), gru_sin_hist (igual pero sin historial: h es un vector aprendido) y gru_con_yr (diagnóstico, con las 9 categóricas). Config en reports/parte2/S6-T2_params.json; OOF en reports/oof/<variante>.csv.
                 Decisión de diseño sobre yr (tomada después de ver la validación): en el fold 3 la validación empieza el 2012-01-01 y el train solo tiene 2011, así que el embedding de yr=1 no se entrena; se excluye en gru y gru_sin_hist.
                 Se consideró excluir además mnth, season, holiday y workingday (dejar solo las 4 categóricas del plan §1); se descartó por decisión del PO (el plan las da como ejemplos) y no se registró ninguna corrida de gru con esa configuración.
                 Bootstrap por días: 2 000 réplicas, semilla 42, sobre las 7 300 filas (diferencia de RMSLE global, variante − referencia).
Resultado:       RMSLE por fold (f1..f5) y media ± std | vs LightGBM (mejora = lgbm − variante) | folds peor | regla | bootstrap (variante − lgbm, IC95%)
                 lgbm (referencia)   0.3902 0.4311 0.4117 0.3412 0.2916 | 0.3732 ± 0.0566
                 lgbm_semillas       0.3851 0.4287 0.4037 0.3372 0.2873 | 0.3684 ± 0.0564
                 gru                 0.3751 0.4112 0.6600 0.4947 0.3408 | 0.4563 ± 0.1274 | −0.0832 | 3 | NO cumple | +0.0938 [+0.0742, +0.1130]   (vs lgbm_semillas: +0.0985 [+0.0782, +0.1182])
                 gru_sin_hist        0.4112 0.4703 0.7620 0.6495 0.4030 | 0.5392 ± 0.1593 | −0.1660 | 5 | NO cumple | +0.1811 [+0.1590, +0.2036]
                 gru_con_yr          0.3729 0.4095 0.6445 0.3683 0.3000 | 0.4190 ± 0.1321 | −0.0459 | 3 | NO cumple | +0.0588 [+0.0392, +0.0772]
                 Variación entre semillas (media de los 5 folds de cada semilla suelta): gru 0.5127 / 0.4570 / 0.4562 (media 0.4753 ± 0.0324; promediar las 3 en log gana 0.0190); gru_sin_hist 0.6071 / 0.5502 / 0.5289; gru_con_yr 0.4694 / 0.4242 / 0.4270.
                 Aporte del historial: gru_sin_hist − gru = +0.0874 [+0.0765, +0.0977] (el historial baja el RMSLE en los 5 folds). Efecto de yr: gru_con_yr − gru = −0.0350 [−0.0441, −0.0261] (mejora en f4 y f5, donde yr=1 sí está en el train).
                 RMSE / MAE medios (gru vs lgbm): 81.5 / 56.4 vs 60.7 / 38.5. Error por tramo horario: la GRU es peor que LightGBM en todos (p. ej. 6-9 h: 0.512 vs 0.396; 0-5 h: 0.480 vs 0.441); sesgo global en log −0.218 vs −0.088 (subpredice).
                 Fold 3: la GRU sesga −0.51 en log (LightGBM −0.19) desde el 1 de enero de 2012; con y sin embedding de yr el sesgo es casi igual (figura 11_sesgo_fold3.png), así que yr no lo explica. Hipótesis: el nivel de demanda de enero de 2012 supera lo visto en 2011 (crecimiento del servicio) y la red lo extrapola peor que los lags de LightGBM. No se ajustó nada mirando ese fold.
                 Ensambles diagnósticos (promedio en log, sin pesos; solo para S6-T5): lgbm_semillas + gru 0.3873 (peor que lgbm_semillas, +0.0215 [+0.0111, +0.0316]); lgbm_semillas + chronos2 0.3565; lgbm_semillas + gru + chronos2 0.3549 (1 fold peor que lgbm, mejora +0.0183, −0.0195 [−0.0295, −0.0106] vs lgbm).
                 Correlación de errores log: gru-lgbm_semillas 0.74; gru-chronos2 0.59.
                 Tiempos (CPU, varios procesos compartiendo la CPU): gru 1 400 s para 15 redes (93 s por red; 6 hilos), gru_con_yr 1 742 s, gru_sin_hist 33 s; inferencia de todos los días de validación (5 folds x 3 semillas) 0.3 s; un día suelto 4-6 ms por red.
                 run_id (MLflow, experimento parte2-validacion): pendiente; el PO los completa tras ejecutar scripts/registrar_S6_T2.py (gru, gru_sin_hist, gru_con_yr).
Decisión:        DESCARTAR la GRU como modelo del sistema: peor que LightGBM en 3 de 5 folds y en la media (0.4563 vs 0.3732), no cumple la regla de adopción y su IC95 % excluye el 0 en contra. Ni siquiera con yr (0.4190).
                 Resultado negativo previsto por el plan: con 240 a 485 días de entrenamiento por fold, la red tiene pocos datos y LightGBM, con lag_24/168/336 ya calculados, es difícil de superar. Gana solo en los folds 1 y 2.
                 Se mantiene como componente posible (no recomendado) y como fuente de embeddings para S6-T6. Propuesta para S6-T5: la GRU no mejora el ensamble LightGBM + Chronos-2 de forma apreciable (0.3549 vs 0.3565).
Fuente consultada: Cho et al. 2014 (GRU); Guo y Berkhahn 2016 (embeddings de entidad); documentación de PyTorch (nn.GRU, nn.Embedding). Plan Parte II §1, §2.1, §2.2 y §3.3.
```
