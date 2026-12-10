# Preguntas probables de la defensa de la Parte II, con respuesta corta

Cada respuesta cita la ficha de [`reports/decisiones.md`](../reports/decisiones.md) de donde sale la cifra; el detalle y los `run_id` están en el [informe de la Parte II](../informe/informe_parte2.md) (anexo A). Las preguntas de la Parte I siguen en [`preguntas_defensa.md`](preguntas_defensa.md). Lo que no se probó se dice como hipótesis o como pendiente.

## A. Resultado final y protocolo

### 1. ¿Cuál es el resultado final de la Parte II y cuánto mejora a la Parte I?
En el test (jul-dic 2012, 4 376 horas) el ensamble C (LightGBM de 5 semillas + Chronos-2 + TCN) da RMSLE **0.3103** frente a **0.3505** de la Parte I: diferencia −0.0401, IC95 [−0.0502, −0.0304] por bootstrap de días, que no contiene el cero. También mejora RMSE (57.50 frente a 69.99), MAE (35.56 frente a 43.11) y R² (0.9315 frente a 0.8985). Ficha 35.

### 2. ¿Cómo sabemos que no se eligió el modelo mirando el test?
La ficha 34 congeló el candidato (C para evaluación, LightGBM para producción) el 2026-12-09, antes de cualquier métrica agregada del test de la Parte II, y prohibió agregar componentes, pesos o ajustes. El script de test (`scripts/predecir_test_S8_T2.py`) primero reproduce el 0.3505 de la Parte I (±0.0005) y se niega a repetir la pasada si el CSV ya existe. La ficha 35 fue redactada después y reporta lo que salió. Fichas 34 y 35.

### 3. ¿Qué regla de adopción se usó y por qué?
Un candidato reemplaza a LightGBM solo si mejora la media de RMSLE en al menos 0.002 y no es peor en más de un fold, además de mirar el IC95 del bootstrap por días. Evita adoptar mejoras que son ruido o que dependen de un solo fold. Plan Parte II §2.1; se aplica en todas las fichas 25 a 32.

### 4. ¿Qué tan fiable es la cifra de validación?
Es algo optimista: los mismos 5 folds se usaron para muchas decisiones y ninguno cubre julio ni agosto. Por eso lo honesto es el test. Aun así la validación no sobreestimó al ensamble: la ventaja en test (−0.0401) fue mayor que en validación (−0.0250). Todos los modelos salieron mejor en test que en validación (brecha −0.023 para LightGBM, −0.038 para C), porque el test es de alta demanda y sin el cambio de nivel de enero a marzo; la explicación de por qué la brecha de C es mayor es una hipótesis. Fichas 34 y 35.

### 5. El test es una sola muestra de seis meses: ¿alcanza?
No generaliza a otros años. El IC95 mide la variación entre días, no entre años; con un solo año de test no se puede medir la variabilidad interanual. Se declara como riesgo en la ficha 35. El trabajo futuro incluye más ventanas de validación hacia adelante.

## B. Resultados negativos y decisiones

### 6. ¿Por qué la TCN sola sale mejor en test (0.3036) y no se eligió?
Porque el candidato se congeló con la validación (ficha 34), donde la TCN sola daba 0.4031, peor que LightGBM en 4 de 5 folds, y C daba 0.3482. Elegir la TCN ahora sería seleccionar con el test y dejaría la cifra sin estimación independiente. Además el 0.3036 es una observación de seis meses; en validación la TCN fallaba en el fold 3 (0.5403). La ficha 35 y la revisión del PO lo dejan escrito: no cambia nada.

### 7. ¿Por qué el ensamble no está en producción?
Tres razones de la ficha 34: Chronos-2 lee el contexto de demanda y clima del dataset y no puede pronosticar 2013; el ensamble exige `torch`, `chronos-forecasting` y unos 0.5 GB de pesos y ~1 GB de RAM, que no caben en el plan gratuito de Render (512 MB); y la diferencia frente a LightGBM en producción no se puede verificar sin datos posteriores a 2012. La app, el simulador y el monitoreo usan LightGBM; el ensamble es un resultado de evaluación.

### 8. ¿Por qué la GRU no supera a LightGBM?
Con 240 a 485 días de entrenamiento por fold la red tiene pocos datos, y LightGBM con `lag_24`, `lag_168` y `lag_336` ya calculados es difícil de superar. Resultados: gru 0.4563, gru_con_yr 0.4190 frente a 0.3732 de LightGBM; peor en 3 de 5 folds, IC95 de la diferencia [+0.0742, +0.1130] (a favor de LightGBM). Gana solo en los folds 1 y 2. En el fold 3 sesga −0.51 en log (LightGBM −0.19); la hipótesis es que el nivel de 2012 supera lo visto en 2011 y la red lo extrapola peor, y no se ajustó nada mirando ese fold. Ficha 27.

### 9. ¿Y la TCN? ¿Por qué se usó entonces?
La TCN sola es peor que LightGBM (0.4031, 4 de 5 folds peor) y se descartó como modelo propio. Pero mejora a la GRU (−0.0233) y dentro del ensamble ayuda: C frente a B (sin TCN) baja 0.0076 con IC95 [−0.0138, −0.0011] y mejora 4 de 5 folds. Se usa como componente, no como modelo principal. Fichas 28 y 30.

### 10. ¿Qué aporta Chronos-2 si por sí solo es peor?
Sin reentrenar da 0.4568 (peor en los 5 folds), pero sus errores están poco correlacionados con los de LightGBM (0.59) y mejora en bicicletas absolutas (RMSE 51.0 frente a 60.7). Es el aporte principal del ensamble: C − E = −0.0217 [−0.0301, −0.0129]. Sobreestima de madrugada (0.674 frente a 0.441) y de noche iguala o supera a LightGBM. Fichas 29 y 30.

### 11. ¿Los embeddings aprendidos sirvieron?
Dentro de la red sí son parte del modelo, pero al inspeccionarlos no muestran estructura limpia: `hr_workingday` no separa laborables de no laborables (silueta 0.008) y `hr` no ordena las horas por demanda. Para días análogos, el calendario simple (0.3277) superó al autoencoder (0.3402, no distinguible) y a la GRU (0.3550 el día completo, 0.4377 el estado oculto). Es un resultado negativo respecto a la hipótesis del plan. Ficha 31.

### 12. ¿Por qué el clustering de la GRU tiene silueta 0.588 y no se usó?
Esa silueta es engañosa: con k = 2 los grupos separan días fríos de baja demanda (2 490 bicis por día, 13 °C) de cálidos (4 720, 23 °C), es decir estación y nivel, no tipo de día (los laborables son 67-69 % en ambos). Una silueta alta no implica una representación útil; el criterio fue la métrica proxy de días análogos. Ficha 31.

### 13. ¿Por qué los análogos quedaron solo como respaldo parcial y no como el respaldo del sistema?
Cuando no hay ningún lag, el LightGBM sin lags (0.4562) supera a los análogos (calendario 0.5065, +0.0338 con IC95 [+0.0067, +0.0617] en contra; autoencoder 0.6986). El respaldo del sistema es el LightGBM sin lags; los análogos sirven para explicar («días parecidos en condiciones») y como referencia cuando hay demanda reciente (0.4231, que no reemplaza al modelo con lags). Ficha 32.

### 14. ¿Cómo se evitó la fuga de datos en análogos y embeddings?
Todo ajuste (GRU, autoencoder, escalado, estandarización, K-Means, UMAP, índices kNN) usa solo días anteriores: en el OOF de análogos, el autoencoder y los candidatos se ajustan solo con el train del fold y nunca con días de la ventana de validación; el kNN busca solo en días anteriores con historial completo; la métrica proxy usa modelos entrenados con días hasta 2012-04-30 para evaluar mayo-junio. El vector del día usa solo lo conocido a las 00:00. En las redes el early stopping usa el último 10 % cronológico del train del fold. Fichas 31 y 32 y plan §2.2.

### 15. ¿Por qué se usó el calendario y no el autoencoder si el autoencoder es «más avanzado»?
Porque la comparación decidió: el calendario fue mejor y el IC de la diferencia con el autoencoder excluye el 0 (−0.1891 [−0.2125, −0.1679] en el escenario sin lags). El PO había preferido el autoencoder para cumplir el punto de embeddings, pero esa preferencia no se aplicó. Además, el autoencoder sin historial queda fuera de su distribución de entrenamiento, así que su cifra mide ese escenario. Ficha 32.

### 16. ¿Por qué se descartó el retuning con Optuna si da la mejor cifra de LightGBM (0.3661)?
Su ventaja sobre las semillas (unas 0.002) es del orden del optimismo de buscar y evaluar en los mismos 5 folds, y combinarlo con semillas no suma (0.3673). Se prefirió `lgbm_semillas` (0.3684, ningún fold peor, IC95 [−0.0069, −0.0027]) como «LightGBM v2» conservador. En el test, `lgbm_semillas` (0.3468) no se distingue de la Parte I (IC95 [−0.0087, +0.0007]). Fichas 25 y 26.

### 17. ¿Por qué promedio simple y no pesos optimizados en el ensamble?
Los pesos ajustados sobre los OOF serían optimistas. Se probaron pesos anidados (D): 0.3476 frente a 0.3482 de C, diferencia −0.0005 [−0.0018, +0.0008], sin ganancia, y los pesos de la TCN eran inestables (bajaban de 0.36 a 0.12 al ver el fold 3). Se quedó con pesos iguales en escala log. Ficha 30.

## C. Errores y limitaciones

### 18. ¿Dónde falla el ensamble?
En feriados (RMSLE 0.612), en Navidad (24 al 26 de diciembre predice 1.9 a 2.3 veces lo real; RMSLE 1.065, 0.899 y 0.836) y en eventos sin precedente: el 30 de octubre, durante Sandy, predice 1.70 veces lo real. De madrugada, la hora más difícil son las 3:00 (0.515). Ficha 35.

### 19. ¿Qué pasó con Sandy y el ensamble?
No lo mitiga: C predice 1.70 veces lo real el 30-oct (LightGBM 1.46; Chronos-2 solo 3.12). Es un evento sin precedente en los datos y los lags tardan días en reflejarlo. En el monitoreo tampoco dispara la alarma de error (solo el 30/10 supera 0.475, con 11 horas registradas, y la regla exige 3 días); el respaldo para eventos de un solo día no es reentrenar. Fichas 33 y 35.

### 20. ¿El clima observado no es hacer trampa?
Es una limitación declarada: no hay pronósticos reales de 2012 en el dataset, así que el clima observado hace de pronóstico (mejor caso). Favorece a los modelos con covariables (Chronos-2 y las redes). Con pronóstico real el margen del ensamble sería menor y no se midió. En la Parte I la prueba de ruido en el clima mostró +6.0 % de RMSLE con ruido de nivel 2. Fichas 23, 29, 35.

### 21. ¿Cuánto mejora el ensamble en bicicletas?
RMSE 57.50 frente a 69.99 (17.9 %) y MAE 35.56 frente a 43.11 (17.5 %). También reduce el sesgo de subestimación: horas subestimadas más de 20 %: 13.8 % frente a 23.2 %, y residuo medio en log −0.013 frente a +0.051. Ficha 35.

## D. MLOps y sistema

### 22. ¿Cómo se garantiza que una cifra del informe se reproduce?
Cada ejecución de MLflow guarda los tags `tarea`, `ficha`, `modelo`, `protocolo`, `datos_sha256` y `git_commit`, los parámetros y semillas, las métricas por fold y el OOF; cada ficha cita su `run_id`. El anexo A del informe lista ficha, `run_id` y archivo. Además `reports/oof/` está versionado y permite rehacer tablas y bootstrap sin reentrenar. La reproducción desde un clon limpio (S8-T5) está pendiente en el plan.

### 23. ¿Qué cubren las pruebas y la integración continua?
`pytest` cubre la carga de datos (17 544 horas, partición), las features (los lags miran solo el pasado), `predict` (rechaza entradas inválidas y devuelve 24 filas), `servicio`, el contrato OOF (todas las filas iguales), los datos de las redes, el ensamble, los análogos, el monitoreo y la app, más una prueba lenta que reproduce el 0.3505. GitHub Actions regenera los modelos (no están en Git) y corre `pytest` en cada push o PR a `main`.

### 24. ¿Por qué Render y no Hugging Face?
El plan preveía un Space de Hugging Face, pero crear el Space exigía plan PRO; el profesor autorizó otro hosting y la app se despliega en Render. Los modelos sí están en el model repo de Hugging Face. El plan gratuito de Render tiene 512 MB, lo que además influyó en que producción sea LightGBM y no el ensamble. La URL pública está pendiente. Plan §9 (S5-T7), ficha 34.

### 25. ¿Qué es el modelo de evaluación y qué el de producción?
Dos modelos con la misma configuración: el de evaluación se entrena con train hasta 2012-06-30 y muestra días del test (nunca vistos); el de producción se entrena con todo el dataset hasta 2012-12-31 y solo alimenta el simulador de 2013. Nunca se muestra «predicción frente a lo real» de 2012 con el de producción porque ya lo vio. Plan §2.4.

### 26. ¿Qué pasa si faltan los lags?
Si falta todo el historial de una hora, el servicio usa el LightGBM sin lags como respaldo (0.4562 en validación). En la Parte I, sin ningún lag la predicción cae 84.8 % (ficha 23). En el test, 0 de 4 376 horas se quedaron sin ningún lag, así que el respaldo no actuó y no influye en la cifra; 105 horas tienen algún lag faltante. Fichas 23, 32 y 35.

## E. Demo y monitoreo

### 27. ¿Qué significa la banda del simulador?
Es el error típico del total diario por día de horizonte, medido en validación con ventanas de 7 días que empiezan en cualquier día: aproximadamente ±16 % el primer día, ±18 % el segundo y entre ±19 % y ±20 % del día 3 al 7. Es **un error típico, no un intervalo de confianza**, y es simétrica aunque el sesgo medio del modelo es negativo (cerca de −11 %). La revisión del PO pidió una banda asimétrica con cuantiles del error firmado; está pendiente. Nota S7-T4 y `reports/app/error_horizonte_todos.csv`.

### 28. ¿Cómo funciona el monitoreo?
Se reprodujo el test día por día con el modelo de evaluación y se calcularon el RMSLE diario, el % de horas con subestimación, el PSI de la demanda y de `lag_24` y los lags faltantes. Alarma de error: RMSLE diario > 0.475 durante 3 días seguidos (3 eventos: 22-25/11, 8-10/12 y 24-26/12). El PSI frente a train está en alarma 128 días (7/07 a 5/11) por estacionalidad y crecimiento, no por fallas, así que se propone como indicador informativo (umbral 0.60), no como disparador. Ficha 33.

### 29. ¿Por qué el PSI no sirve como alarma?
Frente a una referencia fija, la tasa de base en validación (ene-jun 2012 frente a 2011) ya tiene P90 0.58 y P95 0.62: mide estacionalidad y crecimiento. Con 18 meses de historia no separa estacionalidad de deriva. Con umbrales 0.1, 0.25 y 0.4 estaría en alarma 161, 128 y 67 días. Ficha 33.

### 30. ¿El reentrenamiento mensual vale la pena?
Mejora poco: RMSLE global 0.3505 a 0.3469 (−1.0 %). Mejora de agosto a octubre (6.8 %, 3.7 % y 3.3 %) pero empeora un poco en noviembre y diciembre (−0.2 % y −1.0 %). Se propone como rutina de calendario, no como respuesta a alarmas. La evidencia de deriva fuerte es externa: datos de 2026 de Capital Bikeshare tienen unas 3.4 veces la demanda de 2012 (RMSLE cercano a 1.0), lo que obligaría a reentrenar con datos nuevos. Ficha 33 y nota S5-T8.

### 31. ¿El umbral 0.475 no se calibró con el test?
Sí: viene del backtest de la Parte I (ficha 23, P90 sobre el test), así que es una limitación de la ficha 33. Se hizo una calibración complementaria con la validación (P90 0.523, P95 0.606): con 0.523 solo habría 1 evento y 3 días. Por eso la política se presenta como propuesta a aprobar por el grupo.

### 32. ¿Qué es la pestaña «Asistente» y cómo se controla su costo?
La pestaña «Asistente» (extra S7-T5) busca en la documentación (fichas, informe, README y esta guía) con BM25 local, sin modelos de embeddings, y, solo si el servicio tiene `ANTHROPIC_API_KEY`, pide a Claude Haiku 5.5 que redacte la respuesta citando los fragmentos; sin clave o si la API falla, muestra los fragmentos («solo búsqueda»). El costo se limita con pregunta de máximo 500 caracteres, 20 preguntas por sesión, 10 por minuto en total y un límite de gasto mensual fijado en la Consola de Claude. La recuperación se evaluó con estas mismas preguntas (la ficha citada aparece entre los 5 primeros en 0.821); la calidad de la redacción no se midió. Además, el punto de recuperación semántica se cubre con los días análogos (kNN coseno), el modo «parecidos en condiciones» del explorador y su evaluación como respaldo (ficha 32). La recuperación visual no aplica porque el dataset no tiene imágenes.

### 33. ¿Qué parte de la app usa el ensamble?
Las pestañas con días del test permiten superponer GRU, TCN, Chronos-2 y ensamble cuando los modelos están disponibles localmente, y la pestaña «Próxima semana» deja elegir el modelo. El simulador de 2013 usa solo LightGBM de producción. En el despliegue de Render el ensamble no se ofrece por la memoria. Plan §5 y ficha 34.

## F. Visión general

### 34. Si tuvieran una semana más, ¿qué harían?
(1) Medir con pronósticos de clima reales para ver cuánto del margen del ensamble sobrevive. (2) Un ensamble desplegable (LightGBM de semillas con una TCN pequeña) verificado con datos de 2013. (3) La banda asimétrica. (4) Variables de eventos y feriados para Navidad. (5) La reproducción desde un clon limpio (S8-T5). Informe, sección 11.

### 35. ¿Qué es lo más importante que aprendieron del proyecto?
Que en una serie con pocos datos lo que más mejora es reducir la varianza (promediar modelos diversos), no la complejidad de la arquitectura: LightGBM de 5 semillas mejora 0.0048; sumar Chronos-2 y la TCN lleva a 0.3482 en validación y 0.3103 en test, mientras que las redes por separado no superan a LightGBM. Y que se pueden reportar los resultados negativos (GRU, TCN sola, embeddings, análogos) con la misma seriedad que los positivos. Fichas 25 a 35.
