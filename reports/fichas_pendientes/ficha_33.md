## Ficha 33 — Monitoreo y política de actualización (S7-T3)
```text
Tema:            Monitoreo simulado de la operación (métricas diarias, PSI, alarmas) y reentrenamiento mensual
Responsable:     (completar)
Por qué se probó: plan de la Parte II §1 (monitoreo y política de actualización) y S7-T3: saber qué alarmas habría disparado el sistema
                 en jul-dic 2012 y si reentrenar cada mes ayuda.
Qué se hizo:     src/monitoreo.py y notebooks/15_monitoreo.ipynb. Replay diario del 2012-07-01 al 2012-12-31 con src.servicio y el modelo de
                 EVALUACIÓN (historial = real anterior al día). Por día: RMSLE (horas con registro), % de horas con pred < 0.8 * real, totales,
                 lags faltantes, PSI de la demanda (ventana de 14 días hasta el día anterior frente a train, cortes por deciles de train, bins
                 vacíos con epsilon 1e-4) y PSI de lag_24. Alarmas iniciales: PSI > 0.25 durante 7 días seguidos; RMSLE diario > 0.475 (P90 de la
                 ficha 23) durante 3 días seguidos. Política mensual: el día 1 de ago a dic se reentrena (misma configuración que
                 preparar_referencia) con todas las horas con target anteriores y se predice ese mes. El test se usó SOLO para simular operación
                 (plan §2.3); no eligió modelos ni hiperparámetros. Calibración con umbrales alternativos usando también validación (OOF).
Resultado:       RMSLE global del replay 0.3505 (= test de la Parte I); RMSLE diario mediana 0.267, P90 0.491.
                 Reglas iniciales: error, 3 eventos y 10 días (22-25/11 Acción de Gracias, 8-10/12, 24-26/12); PSI de la demanda en alarma 128 días
                 (7/07 a 5/11), PSI de lag_24 129 días (casi idéntico: es la demanda desplazada un día).
                 Sandy (29-30/10): solo el 30/10 supera 0.475 (0.679, 11 horas registradas); NO dispara la alarma de error (exige 3 días) y el PSI
                 ya estaba alarmado por estacionalidad.
                 Calibración: PSI con 0.1 / 0.25 / 0.4: 161 / 128 / 67 días en alarma; la tasa de base de validación (ene-jun 2012 frente a 2011)
                 tiene P90 0.58 y P95 0.62, así que el PSI frente a una referencia fija mide estacionalidad. RMSLE diario en validación (OOF):
                 P80 0.433, P90 0.523, P95 0.606; sobre el replay: 0.433 -> 3 eventos/12 días, 0.475 -> 3/10, 0.523 -> 1/3.
                 Política mensual (RMSLE sin -> con reentrenar): ago 0.2431 -> 0.2266, sep 0.2900 -> 0.2793, oct 0.3085 -> 0.2983, nov 0.4117 -> 0.4125,
                 dic 0.4661 -> 0.4707; global 0.3505 -> 0.3469 (-1.0 %).
                 run_id de MLflow: (pendiente: lo crea el PO con scripts/registrar_S7_T3.py)
Decisión:        PROPUESTA (a aprobar por el grupo): alarma de error con RMSLE diario > 0.475 durante 3 días (sin cambio); PSI > 0.60 durante 7 días
                 solo como indicador informativo (no dispara reentrenamiento); lag_24 sin alarma propia; reentrenamiento mensual como rutina de
                 calendario. Sandy y otros eventos de un solo día se atienden con el respaldo de días análogos (S7-T1), no reentrenando.
                 Limitaciones: el 0.475 salió del backtest del propio test (ficha 23); con 18 meses de historia el PSI no separa estacionalidad de
                 deriva; la mejora mensual es pequeña y desigual (nov y dic empeoran); el 8-10/12 queda sin explicación de calendario.
Fuente consultada: plan §2.3, §2.4 y S7-T3; ficha 23 (backtest y deriva). Regla práctica de PSI (0.1 / 0.25) de la literatura de riesgo de crédito.
```
