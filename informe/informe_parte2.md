# Predicción de la demanda horaria de bicicletas compartidas: Parte II (Deep Learning, MLOps, recuperación y demo integrada)

**Proyecto Integrador, Parte II · Continuación del informe técnico de la Parte I** ([`informe_tecnico.pdf`](informe_tecnico.pdf))
Equipo: Joan Marcelo Riveros Soria, Alejandro Miguel Pardo Romano y Jose Andres Manzaneda Manzaneda · Dataset: UCI *Bike Sharing Dataset* (Capital Bikeshare, Washington D.C.), fecha de acceso 17/10/2026.
**URL de la demo:** <https://bike-sharing-demanda.onrender.com/> (Render, plan gratuito; guía en [`../docs/despliegue_render.md`](../docs/despliegue_render.md)). La primera visita puede tardar en despertar el servicio.

> Toda cifra de este informe sale de una ficha de [`reports/decisiones.md`](../reports/decisiones.md) (fichas 25 a 35 para la Parte II), de un JSON de `reports/parte2/`, de un CSV de `reports/monitoreo/` o `reports/oof/`. Cuando una ficha cita su `run_id` de MLflow, se indica; el anexo A reúne la trazabilidad ficha, `run_id` y archivo. No se calculó ninguna métrica nueva para este documento.

---

## Resumen ejecutivo

La Parte I dejó un LightGBM con RMSLE 0.3505 en el test (jul-dic 2012). En la Parte II se probaron redes neuronales (GRU y TCN), un modelo fundacional preentrenado (Chronos-2), ensambles, embeddings, días análogos y un monitoreo con política de actualización, y todo se integró en una app con seis pestañas con modelos y un asistente sobre la documentación, pruebas automáticas y registro de experimentos en MLflow.

**Cifra final (test, jul-dic 2012, evaluado una sola vez con el candidato congelado antes de verlo; ficha 35):**

| Modelo | RMSLE | RMSE | MAE | R² | RMSLE en validación |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LightGBM de la Parte I | 0.3505 | 69.99 | 43.11 | 0.8985 | 0.3732 |
| LightGBM promediando 5 semillas | 0.3468 | 71.44 | 44.25 | 0.8943 | 0.3684 |
| **Ensamble C** (LightGBM de 5 semillas + Chronos-2 + TCN) | **0.3103** | **57.50** | **35.56** | **0.9315** | 0.3482 |

La diferencia del ensamble frente a la Parte I es **−0.0401 de RMSLE, con IC95 [−0.0502, −0.0304]** por bootstrap de días (2 000 réplicas, semilla 42): no contiene el cero. Equivale a una mejora de 11.5 % en RMSLE, 17.9 % en RMSE y 17.5 % en MAE. La ventaja en test (−0.0401) fue mayor que en validación (−0.0250), así que la validación no sobreestimó el ensamble.

**Decisión de producción (ficha 34): LightGBM, no el ensamble.** La app, el simulador de 2013 y el monitoreo usan LightGBM porque (a) Chronos-2 lee el contexto de demanda y clima del dataset y no puede pronosticar 2013, (b) el ensamble exige `torch`, `chronos-forecasting` y unos 0.5 GB de pesos y ~1 GB de RAM, que no caben en el plan gratuito de Render (512 MB), y (c) la ventaja del ensamble en producción no se puede verificar sin datos posteriores a 2012. El ensamble queda como resultado de evaluación del informe.

**Resultados negativos que se reportan igual:** la GRU (0.4563; con embedding de año 0.4190) y la TCN sola (0.4031) no superaron a LightGBM en validación; Chronos-2 sin reentrenar tampoco (0.4568); los embeddings aprendidos no mejoraron los días análogos (el calendario simple ganó) y los análogos no superaron al LightGBM sin lags como respaldo (0.5065 frente a 0.4562). Cada uno tiene su ficha.

---

## 1. Protocolo de evaluación (heredado de la Parte I y ampliado)

- **Validación temporal:** `get_cv(gap=24)` sobre las 13 003 horas con target de train (hasta 2012-06-30), 5 folds de `TimeSeriesSplit` expansivo, **nunca K-Fold aleatorio**. Métrica principal: RMSLE; secundarias: RMSE, MAE y R².
- **Horizonte:** día siguiente, pronóstico emitido a las 00:00 (24 horas); lags disponibles `lag_24`, `lag_168`, `lag_336`.
- **Contrato de predicciones fuera de muestra (OOF):** cada modelo guarda `reports/oof/<modelo>.csv` con `fecha_hora, fold, y_true, pred, modelo`, siempre sobre las mismas 7 300 filas de validación (`tests/test_oof.py` lo verifica). Con esos archivos se hacen tablas, bootstrap por días y ensambles sin reentrenar.
- **Regla de adopción:** un candidato reemplaza al LightGBM solo si mejora la media en al menos 0.002 y no es peor en más de un fold. Se acompaña de bootstrap por bloques de días (2 000 réplicas, semilla 42).
- **Control de fuga:** escalado, encoders, embeddings, índices kNN y PSI se ajustan solo con el train del fold o con el período anterior al día consultado; `casual`, `registered`, `instant` y `dteday` nunca son entradas del modelo (en el explorador de la app se muestran solo como descripción). El early stopping de las redes usa el último 10 % cronológico del train del fold, nunca el fold de validación. La ventana de historial de las redes y el vector del día usan solo información disponible a las 00:00.
- **Test una sola vez más:** el test ya se usó en la Parte I (0.3505). En la Parte II se evaluó una única vez (S8-T2) con el candidato **congelado antes** en la ficha 34. Antes de calcular cualquier métrica del candidato, el script reprodujo el 0.3505 de la Parte I (control con tolerancia ±0.0005: cumplido). El monitoreo y la demo reproducen días del test solo para simular operación; nada se eligió con ellos.
- **Dos modelos, dos usos:** el *modelo de evaluación* (train hasta 2012-06-30) sirve para validación, test, monitoreo y las pestañas que muestran días reales del test; el *modelo de producción* (todo el dataset, hasta 2012-12-31) solo alimenta el simulador de 2013. Nunca se usa el de producción para mostrar «predicción frente a lo real» en 2012.
- **Optimismo declarado:** los mismos 5 folds se usaron para muchas decisiones (Parte I y Parte II), así que las diferencias pequeñas en validación son algo optimistas. La cifra honesta es la del test.

Figura de apoyo: ![Tabla principal de la evaluación final](../reports/parte2/figuras/16_tabla_principal.png)

---

## 2. Deep Learning apropiado al problema

**Elección.** El plan fijó una GRU como modelo principal (lee 336 h de historial y el clima y calendario de las 24 h a pronosticar, y predice las 24 h a la vez), una TCN como segunda arquitectura y Chronos-2 como benchmark sin reentrenar. Se descartaron la GNN (no hay grafo: la demanda es el total de la ciudad) y un transformer entrenado desde cero (unos 540 días de train).

**GRU (ficha 27, notebook 11).** Embeddings de entidad para las categóricas, GRU de una capa (hidden 64, 20 279 parámetros) sobre el historial y un MLP por hora; pérdida MSE sobre `log1p` (equivale a optimizar RMSLE); Adam, early stopping con el último 10 % cronológico; 3 semillas promediadas en escala log.

| Variante | RMSLE validación | Folds peor que LightGBM |
| :--- | :---: | :---: |
| gru (sin embedding de año) | 0.4563 ± 0.1274 | 3 |
| gru_sin_hist (sin historial) | 0.5392 ± 0.1593 | 5 |
| gru_con_yr (con las 9 categóricas) | 0.4190 ± 0.1321 | 3 |

Lectura: **la GRU no supera a LightGBM** (0.3732). El historial sí aporta (quitarlo empeora 0.0874 con IC95 [+0.0765, +0.0977], en los 5 folds) y la GRU gana solo en los folds 1 y 2. El fold 3 (la validación empieza el 2012-01-01 y el train solo tiene 2011) es el que la hunde: sesgo de −0.51 en log (LightGBM −0.19). La hipótesis es que el nivel de demanda de 2012 supera lo visto en 2011 y la red lo extrapola peor que los lags de LightGBM; no se ajustó nada mirando ese fold. Corrección del PO en la ficha: la exclusión inicial del embedding de año se decidió leyendo mal qué OOF correspondía a cada variante; la GRU de referencia es `gru_con_yr`. Con 240 a 485 días de entrenamiento por fold, la red tiene pocos datos y LightGBM con tres lags es difícil de superar.

**TCN (ficha 28).** Mismo protocolo y cabeza; solo cambia el codificador del historial: 7 bloques residuales con convoluciones causales dilatadas (campo receptivo 509 h, 50 841 parámetros). Resultado: **0.4031 ± 0.0956**, peor que LightGBM en 4 de 5 folds (IC95 de la diferencia +0.0355 [+0.0223, +0.0488]); mejor que la GRU (−0.0233 [−0.0337, −0.0117]), pero esa ventaja viene del fold 3 y del 5. Se descartó como modelo propio; se mantiene como componente del ensamble.

**Chronos-2 sin reentrenar (ficha 29, notebook 12).** Transformer preentrenado (`amazon/chronos-2`, 119 M de parámetros, ~456 MB), con clima y calendario como covariables futuras y 1 008 h de contexto: **0.4568 ± 0.0254**, peor que LightGBM en los 5 folds. Las covariables ayudan (+0.0368 [+0.0139, +0.0618] sin ellas) y el contexto largo también. Sobreestima de madrugada (RMSLE 0.674 frente a 0.441 de LightGBM en 0-5 h) pero iguala o supera a LightGBM desde las 17 h, y es mejor en bicicletas absolutas (RMSE 51.0 frente a 60.7). Latencia en CPU: 0.45 s por día. Conclusión de la ficha: un modelo fundacional sin reentrenar no alcanza al modelo entrenado, pero aporta diversidad (correlación de errores 0.59 con LightGBM).

**Ensamble (ficha 30, `src/ensamble.py`).** Promedio en escala log (`expm1(Σ wᵢ·log1p(predᵢ))`). Los candidatos se fijaron antes de ver resultados y no se agregaron otros; los pesos no se ajustan sobre los OOF (se probaron pesos anidados, que no ayudaron).

| Candidato | Validación | Mejora vs LightGBM | Folds peor | Regla |
| :--- | :---: | :---: | :---: | :---: |
| A lgbm_semillas | 0.3684 ± 0.0564 | +0.0048 | 0 | cumple |
| B A + chronos2 | 0.3565 ± 0.0372 | +0.0167 | 2 | no cumple |
| **C A + chronos2 + tcn** | **0.3482 ± 0.0445** | **+0.0250** | 1 (f4) | **cumple** |
| D C con pesos anidados | 0.3476 ± 0.0453 | +0.0255 | 1 | cumple, sin ganancia sobre C (−0.0005 [−0.0018, +0.0008]) |
| E A + tcn | 0.3669 ± 0.0699 | +0.0062 | 1 (f3) | cumple, no reemplaza a A |

C gana a LightGBM (−0.0261 [−0.0358, −0.0172]), a A (−0.0214 [−0.0309, −0.0128]) y a B (−0.0076 [−0.0138, −0.0011]). Chronos-2 es el aporte principal (C − E = −0.0217 [−0.0301, −0.0129]) y la TCN sola no aporta al promedio con A (E − A = +0.0004), pero sobre B sí. El criterio de elección tuvo una lectura literal y otra escalonada; la aclaración se hizo al ver los resultados y está escrita en la ficha, con la decisión del PO de adoptar la escalonada.

**Evaluación final en test (ficha 35, notebook 16).** Ya resumida arriba. Además: C es mejor en los 6 meses (RMSLE mensual C / Parte I: jul 0.284/0.333, ago 0.227/0.243, sep 0.267/0.290, oct 0.288/0.308, nov 0.356/0.412, dic 0.406/0.466) y en el 61.8 % de las horas; reduce el sesgo (residuo medio en log −0.013 frente a +0.051; horas subestimadas más de 20 %: 13.8 % frente a 23.2 %). Por componentes (descripción, sin respaldo): TCN sola 0.3036, LightGBM de 5 semillas 0.3468, Chronos-2 0.4389. **La TCN sola quedó mejor que C en el test (0.3036 frente a 0.3103), pero no se eligió**: el candidato se congeló con la validación (ficha 34), donde la TCN sola era 0.4031, y elegirla ahora sería seleccionar con el test. El IC de C frente a LightGBM de 5 semillas es −0.0365 [−0.0473, −0.0264]; LightGBM de 5 semillas frente a la Parte I es −0.0036 [−0.0087, +0.0007], que contiene el cero.

Figuras: ![Tabla de componentes](../reports/parte2/figuras/16_componentes.png) ![RMSLE mensual](../reports/parte2/figuras/16_rmsle_mensual.png) ![RMSLE diario](../reports/parte2/figuras/16_rmsle_diario.png) ![Sesgo](../reports/parte2/figuras/16_sesgo.png) ![Errores por hora, tipo de día y clima](../reports/parte2/figuras/16_errores_hora_tipo_clima.png) ![Sandy](../reports/parte2/figuras/16_sandy.png). De validación: ![Redes por fold](../reports/parte2/figuras/11_por_fold.png) ![Ensamble](../reports/parte2/figuras/11_ensamble.png) ![TCN por fold](../reports/parte2/figuras/11_tcn_por_fold.png) ![Chronos-2 por fold](../reports/parte2/figuras/12_chronos_por_fold.png) ![Sesgo del fold 3](../reports/parte2/figuras/11_sesgo_fold3.png).

---

## 3. Embeddings y representaciones avanzadas

**Embeddings de entidad (dentro de la red).** `hr`, `weekday`, `weathersit`, `hr_workingday` y el resto de categóricas entran con embeddings de dimensión `min(8, (card+1)//2)` (Guo y Berkhahn 2016). La ficha 31 (notebook 13) los inspeccionó en la GRU `gru_con_yr`: **no se lee una estructura limpia**. `hr_workingday` no separa laborables de no laborables (silueta por etiqueta 0.008), `hr` no ordena las horas por demanda en 2D (|corr| de PC1 con la demanda 0.04) y `weathersit` (dim 2) no tiene interpretación geométrica clara. Hay información redundante (workingday, holiday y weekday entran por separado), lo que ayuda a explicar el resultado.

**Embedding del día y clustering (ficha 31).** Se compararon cuatro representaciones del día, todas con lo conocido a las 00:00: estado oculto de la GRU (64), día completo de la GRU (101), autoencoder 16-128-16 (16) y una referencia de calendario simple sin aprendizaje (22). Silueta de K-Means (mejor k): GRU h 0.588 (k=2), día completo 0.413 (k=2), autoencoder 0.166 (k=2), calendario 0.184 (k=4); la Parte I tenía 0.18 sobre horas (no es comparable estrictamente). Las siluetas altas de la GRU son engañosas: los dos grupos (k=2) separan días fríos de baja demanda (2 490 bicis por día, 13 °C) de cálidos (4 720, 23 °C), es decir estación y nivel, no tipo de día (el % de laborables es igual, 67-69 %).

**Métrica proxy para elegir la representación** (60 días de train, 7 vecinos por coseno solo entre días anteriores, perfil reescalado al nivel reciente, modelos ajustados hasta 2012-04-30): calendario simple **0.3277**; autoencoder 0.3402 (+0.0122, IC95 [−0.0063, +0.0305]; no distinguible del calendario); GRU día completo 0.3550; GRU h 0.4377; perfil de los 7 días previos sin vecinos 0.5816.

**Resultado negativo respecto a la hipótesis del plan:** con el reescalado al nivel reciente, el estado oculto de la GRU **no aporta** a los días análogos y es la peor opción por sí solo; la mejor representación es la más simple. La decisión del PO fue probar primero el autoencoder (la representación aprendida que pide el punto de embeddings) y dejar que la comparación en S7-T1 decidiera. Limitaciones declaradas: 60 días de evaluación, una sola ventana (mayo-junio 2012) y semilla única en el CSV final. Se exportaron `reports/parte2/embeddings_dia.csv` (calendario, 22 columnas, 731 filas) y `reports/parte2/embeddings_dia_aprendido.csv` (autoencoder, 16 columnas).

Figuras: ![UMAP de los días](../reports/parte2/figuras/13_umap_dias.png) ![Silueta por k](../reports/parte2/figuras/13_silueta_k.png) ![Embeddings de la hora](../reports/parte2/figuras/13_entidad_hr.png) ![Embeddings de weathersit y weekday](../reports/parte2/figuras/13_entidad_weathersit_weekday.png) ![Proxy de análogos](../reports/parte2/figuras/13_proxy_analogos.png).

---

## 4. MLOps: tracking, versionado e inferencia

- **Tracking con MLflow** (`src/tracking.py`, único módulo que habla con MLflow). Backend SQLite (`sqlite:///mlflow.db`) y artefactos en `mlruns/`, ambos fuera de Git. Experimentos `parte2-validacion`, `parte2-produccion` y `parte2-test-final`. Cada ejecución lleva los tags `tarea`, `ficha`, `modelo`, `protocolo`, `datos_sha256` (hash de `hour.csv`) y `git_commit`, los parámetros y semillas, las métricas por fold (`rmsle_fold_1` a `rmsle_fold_5`, media y desviación) y el OOF como artefacto; las métricas del test llevan el prefijo `test_`. Cada ficha cita su `run_id` (anexo A): cualquier cifra se reconstruye desde su ejecución.
- **Fachada de inferencia** `src/servicio.py`: la app y las pruebas solo importan este módulo. Contrato `Predictor.predecir_dia(fecha, pronostico, historial_cnt, feriado)` que devuelve 24 filas (`hr`, `prediccion`, `lags_faltantes`, `respaldo`) y reutiliza la validación de `src/predict.py`; `pronosticar_semana` encadena hasta 7 días con las predicciones de los días anteriores como historial. Predictores: `lgbm`, `lgbm_semillas`, `gru`, `tcn`, `chronos2` y `ensamble` (los dos usos, evaluación y producción, solo existen para `lgbm` y el respaldo).
- **Respaldo cuando faltan los lags:** si falta todo el historial de una hora, el servicio usa el LightGBM sin lags (0.4562 en validación). La Parte I mostró que sin ningún lag la predicción cae 84.8 %; el aviso de `predict.py` se mantiene.
- **Pruebas y CI:** `tests/` (pytest) cubre `data_loader`, `features` (los lags miran solo el pasado), `predict` (rechaza entradas inválidas, devuelve 24 filas), `servicio`, el contrato OOF, `dl/datos`, `dl/modelos`, `ensamble`, `analogos`, `monitoreo`, `clima`, la app y una prueba lenta que reproduce el 0.3505 de la Parte I. GitHub Actions (`.github/workflows/pruebas.yml`) instala las dependencias, entrena los modelos de evaluación y producción (los modelos no están en Git) y ejecuta `pytest`.
- **Versionado:** código en Git; datos fijos (dos CSV) con el hash SHA-256 registrado en cada ejecución (no se usó DVC); `models/`, `mlruns/` y `data/processed/` fuera de Git. Modelos de evaluación y producción publicados en un *model repo* de Hugging Face con *model card* (`JoanRiveros/bike-sharing-demand-modelos`, según `app/modelos_hf.py` y el README).
- **Costo de producción del ensamble** (ficha 30, CPU, un día de ejemplo): 5 LightGBM (~8 MB, ~65 ms), 3 TCN (0.22 MB c/u, ~1.4 ms + 2 ms de preparación) y Chronos-2 (478 MB en memoria, 0.70 s por día con 2 hilos y 0.36 s con 8); total ≈ 0.8 s por día con 2 hilos, ≈ 6 s para una semana encadenada.

Figura: ![Mejoras rápidas por fold](../reports/parte2/figuras/10_mejoras_por_fold.png)

**Mejoras rápidas de LightGBM (fichas 25 y 26, notebook 10).** Se formalizó lo que había mostrado una prueba rápida: lo que mejora es reducir la varianza.

| Variante | Validación | Mejora | Folds peor | IC95 de la diferencia |
| :--- | :---: | :---: | :---: | :---: |
| LightGBM de la Parte I | 0.3732 ± 0.0566 | n/a | n/a | n/a |
| lgbm_semillas (5 semillas) | 0.3684 ± 0.0564 | +0.0048 | 0 | [−0.0069, −0.0027] |
| lgbm_xgb (con XGBoost) | 0.3710 ± 0.0566 | +0.0021 | 1 | [−0.0046, +0.0003], incluye el 0 |
| lgbm_optuna (60 pruebas) | 0.3661 ± 0.0576 | +0.0071 | 0 | [−0.0103, −0.0036] |
| lgbm_optuna_semillas | 0.3673 ± 0.0597 | +0.0059 | 0 | [−0.0091, −0.0030] |

El retuning con Optuna es el nominalmente mejor, pero su margen sobre las semillas (unas 0.002) es del orden del optimismo de buscar y evaluar en los mismos folds, de modo que se mantuvo `lgbm_semillas` como «LightGBM v2» conservador. En el test, lgbm_semillas (0.3468) no se distingue de la Parte I (0.3505).

---

## 5. RAG o recuperación semántica

**Qué se implementó y qué no.** El núcleo fue **recuperación semántica de días análogos** (ficha 32, notebook 14, `src/analogos.py`): `NearestNeighbors` con distancia coseno, k = 7 (fijado sin mirar los folds; 5 y 10 solo como sensibilidad) sobre el vector del día conocido a las 00:00, buscando solo en días anteriores; la predicción es el perfil medio de los análogos reescalado. Además se implementó el **asistente de texto sobre la documentación** (tarea extra S7-T5, pestaña «Asistente», `src/rag/`): el corpus son 166 fragmentos (90 de las fichas de `reports/decisiones.md`, 24 del informe, 17 del README y 35 preguntas de defensa) en `reports/app/rag_corpus.jsonl`; la búsqueda es BM25 local (sin torch ni embeddings, +1.5 MB de RAM) y la redacción la hace Claude Haiku 5.5 por la API de Anthropic **solo si el servicio tiene `ANTHROPIC_API_KEY`**; sin clave o ante cualquier fallo muestra los fragmentos con su fuente («solo búsqueda»). Protecciones de costo: pregunta de máximo 500 caracteres, 20 preguntas por sesión y 10 por minuto en total. **Evaluación de la recuperación** (sin llamar a la API; `scripts/evaluar_rag.py`, `reports/parte2/S7-T5_eval_recuperacion.json`): de las 35 preguntas de defensa, 28 citan fichas en su respuesta; buscando sin el propio documento de preguntas, la ficha citada aparece entre los 5 primeros fragmentos en **23 de 28 (acierto@5 = 0.821)** y en el primer lugar en 8 de 28 (acierto@1 = 0.286). No hizo falta ajustar nada (el umbral era 70 % en @5). Es una evaluación de la recuperación, no de la calidad de la redacción de Claude, que no se midió. La recuperación visual no aplica: el dataset no tiene imágenes.

**Evaluación como respaldo** (escenario sin ningún lag; OOF con `get_cv(gap=24)`, autoencoder, escalado y candidatos ajustados solo con el train del fold):

| Modelo | Validación | Frente a LightGBM sin lags |
| :--- | :---: | :---: |
| lgbm_sin_lags | 0.4562 ± 0.1905 | n/a |
| analogos_calendario | 0.5065 ± 0.1357 | +0.0338 [+0.0067, +0.0617]: peor |
| analogos_autoencoder | 0.6986 ± 0.1412 | +0.2229 [+0.1958, +0.2515]: peor en 5 de 5 folds |

**Decisión.** Los análogos **no** cumplen la regla de adopción frente al LightGBM sin lags: el respaldo del sistema es el **LightGBM sin lags**. El autoencoder pierde frente al calendario con diferencia clara (−0.1891 [−0.2125, −0.1679]), por lo que la preferencia previa del PO por la representación aprendida no se aplicó: la comparación decidió. Una limitación importante: el autoencoder sin historial queda fuera de su distribución de entrenamiento, así que su cifra mide ese escenario y no su valor con historial. Referencia (no es «sin lags»): con demanda reciente, el calendario llega a 0.4231.

**Para qué sirven en la app.** Como **explicación** («días parecidos en condiciones», `reports/app/analogos.csv`, representación calendario, 716 días con análogos) y en el **explorador de días parecidos**, que tiene dos modos: parecidos en demanda (descriptivo, `reports/app/dias.csv`) y parecidos en condiciones (los análogos de la ficha 32). Ejemplos del notebook 14: día normal 2012-05-16 RMSLE 0.270, feriado 2012-05-28 0.361 (los análogos son otros feriados y lunes) y día lluvioso 2012-04-22 1.494 (pocos análogos lluviosos y de otro nivel). Las limitaciones están en la ficha: la tabla `analogos.csv` es descriptiva y un día fuera de 2011-2012 da error por falta del vector.

Figuras: ![Análogos frente a LightGBM sin lags](../reports/parte2/figuras/14_analogos_vs_lgbm_sin_lags.png) ![Ejemplos de análogos](../reports/parte2/figuras/14_ejemplos_analogos.png)

---

## 6. Demo del sistema integrado

La app (`app/app.py`, Gradio) solo arma las pestañas; la lógica de modelos vive en `src/servicio.py` y en `src/clima.py`. No entrena ni simula nada pesado en vivo: todo lo costoso se precalcula en los notebooks (`reports/app/`, `reports/monitoreo/`). Toda entrada pasa por la validación de `predict.py`. Cada pestaña muestra sus avisos de limitación (demanda total de la ciudad, clima observado como pronóstico, extrapolación fuera del rango de entrenamiento).

| # | Pestaña | Modelo | Qué hace |
| :-: | :--- | :--- | :--- |
| 1 | Reproducir un día real | Evaluación | Elige un día del test (o un ejemplo: día normal 2012-09-19, lluvia 2012-10-02, Labor Day 2012-09-03, Sandy 2012-10-30) y ve las 24 h predichas frente a lo real, con RMSLE y total; puede superponer GRU, TCN, Chronos-2 y ensamble. |
| 2 | ¿Y si el clima cambia? | Evaluación | Cambia el clima de un día real (plantillas, bloques horarios o deltas de temperatura, humedad y viento, limitados al rango de entrenamiento) y ve la curva nueva frente a la original. |
| 3 | Próxima semana | Evaluación | Elige un lunes del test y ve 7 días encadenados frente a lo real; la banda de referencia sale del error por horizonte de la validación. |
| 4 | Simulador: después del dataset | **Producción** (LightGBM) | Se simula que hoy es 31/12/2012; ingresa el clima de 1 o 7 días de enero de 2013 y ve la demanda con banda de incertidumbre y comparación con el mismo día de 2012. |
| 5 | Días parecidos | Descriptivo / análogos | Filtros, rankings y comparación de un día con sus parecidos (en demanda o en condiciones). |
| 6 | Monitoreo | Evaluación (precalculado) | Simulación diaria del test: métricas, alarmas, Sandy y reentrenamiento mensual. |

Estado frente al plan: la séptima pestaña, «Asistente» (RAG, extra, sección 5), está implementada; funciona sin clave en modo «solo búsqueda» y con Claude Haiku 5.5 cuando el servicio tiene credenciales (API de Anthropic con `ANTHROPIC_API_KEY`, o Amazon Bedrock con credenciales de AWS). La app tiene **seis pestañas con modelos y una de asistente**.

**Detalles del simulador.** `src/clima.py` convierte el ingreso por día (condición, temperatura mínima y máxima, humedad, viento) en 24 horas con la curva diurna típica del dataset; `atemp` se estima por regresión lineal sobre temperatura, humedad y viento (R² 0.977); los feriados de EE. UU. de 2013 se marcan automáticamente. La banda es `predicción × (1 ± error medio del total diario)` por día de horizonte (error del total en validación: 0.164 en el día 1, 0.183 en el 2 y entre 0.188 y 0.195 del día 3 al 7; sesgo del total entre −0.108 y −0.121), calculada con ventanas de 7 días que empiezan en cualquier día de la validación (`reports/app/error_horizonte_todos.csv`). Es el **error típico, no un intervalo de confianza**, y el sesgo es negativo (el modelo se queda corto cerca de −11 %); la revisión del PO pidió cambiar la banda simétrica por una asimétrica con cuantiles del error firmado, **pendiente** (S8-T4). El aviso visible es: «Estamos simulando que hoy es 31/12/2012 para tener datos en los cuales basarnos», y se advierte que los últimos 14 días del historial son fiestas de fin de año.

**Despliegue.** El plan preveía un Space de Hugging Face, pero la cuenta gratuita no permitía crearlo (exigía plan PRO); el profesor autorizó otro hosting y el despliegue se hace en **Render** (guía en `docs/despliegue_render.md`). Los modelos se publican en el model repo de Hugging Face y la app los descarga al arrancar. **URL de la demo:** <https://bike-sharing-demanda.onrender.com/>. La app gratuita se duerme tras inactividad, por eso el [guion de demo](../docs/guion_demo_parte2.md) incluye un plan B local.

---

## 7. Monitoreo y política de actualización

**Qué se hizo (ficha 33, notebook 15, `src/monitoreo.py`).** Replay diario del test (2012-07-01 a 2012-12-31) con el modelo de evaluación, historial real anterior a cada día. Por día: RMSLE (horas con registro), % de horas con predicción menor a 0.8 veces lo real, totales, lags faltantes, PSI de la demanda (ventana de 14 días frente a train, cortes por deciles de train) y PSI de `lag_24`. Alarmas iniciales: PSI > 0.25 durante 7 días seguidos; RMSLE diario > 0.475 (el P90 de la ficha 23) durante 3 días seguidos. El test se usó solo para simular operación, no para elegir modelos ni hiperparámetros.

**Resultados.** El RMSLE global del replay es 0.3505 (igual al test de la Parte I); RMSLE diario: mediana 0.267, P90 0.491.

- **Alarma de error:** 3 eventos (22 a 25/11, alrededor de Acción de Gracias; 8 a 10/12; 24 a 26/12), 10 días en total. El 24 a 26/12 es el peor (RMSLE diario máximo 1.170). El 8 a 10/12 queda sin explicación de calendario.
- **PSI:** con las reglas iniciales la alarma de PSI de la demanda cubre 128 días (7/07 a 5/11) y la de `lag_24` 129 días: casi idéntica, porque `lag_24` es la demanda desplazada un día. Con umbrales de 0.1, 0.25 y 0.4 serían 161, 128 y 67 días en alarma. La tasa de base en validación (ene-jun 2012 frente a 2011) tiene P90 0.58 y P95 0.62: **el PSI frente a una referencia fija mide estacionalidad y crecimiento, no fallas**, y con 18 meses de historia no separa estacionalidad de deriva.
- **Sandy (29-30/10):** solo el 30/10 supera 0.475 (0.679, con 11 horas registradas); **no dispara la alarma de error** (exige 3 días) y el PSI ya estaba alarmado por estacionalidad.
- **Calibración del umbral de error:** en validación (OOF) el RMSLE diario tiene P80 0.433, P90 0.523, P95 0.606; sobre el replay, 0.433 da 3 eventos y 12 días, 0.475 da 3 y 10, 0.523 da 1 y 3.
- **Política mensual de reentrenamiento:** el primer día de agosto a diciembre se reentrena con todo lo anterior y se predice ese mes.

| Mes | RMSLE sin reentrenar | RMSLE reentrenando | Mejora |
| :--- | :---: | :---: | :---: |
| Ago | 0.2431 | 0.2266 | 6.8 % |
| Sep | 0.2900 | 0.2793 | 3.7 % |
| Oct | 0.3085 | 0.2983 | 3.3 % |
| Nov | 0.4117 | 0.4125 | −0.2 % |
| Dic | 0.4661 | 0.4707 | −1.0 % |
| Global (jul-dic) | 0.3505 | 0.3469 | 1.0 % |

**Política propuesta (a aprobar por el grupo):** alarma de error con RMSLE diario > 0.475 durante 3 días (sin cambio); PSI > 0.60 durante 7 días solo como indicador informativo (no dispara reentrenamiento); `lag_24` sin alarma propia; reentrenamiento mensual como rutina de calendario. Los eventos de un solo día (Sandy) se atienden con respaldo, no reentrenando. Los archivos de la pestaña son `reports/monitoreo/{diario,alarmas,umbrales,politica_mensual}.csv`.

**Limitaciones.** El umbral 0.475 salió del backtest del propio test (ficha 23); la mejora mensual es pequeña y desigual (noviembre y diciembre empeoran); y 18 meses de historia no bastan para un PSI significativo. Evidencia de deriva real fuera del dataset (nota S5-T8): datos de 2026 de Capital Bikeshare tienen una demanda unas 3.4 veces la de 2012 y el mismo modelo daría un RMSLE cercano a 1.0; por eso no se integraron como predicción y se citan solo como evidencia de que el reentrenamiento periódico es indispensable.

Figuras: ![Alarmas en eventos](../reports/parte2/figuras/15_eventos_alarma.png) ![PSI](../reports/parte2/figuras/15_psi.png) ![RMSLE diario](../reports/parte2/figuras/15_rmsle_diario.png) ![Reentrenamiento](../reports/parte2/figuras/15_reentrenamiento.png)

---

## 8. Arquitectura del sistema

```text
 DATOS Y ENTRENAMIENTO                         SERVICIO (src/servicio.py, fachada unica)
 +---------------------------+                 +----------------------------------------------+
 | hour.csv + hash SHA-256   |                 | predict.py: validacion de entradas           |
 | notebooks 10 a 16, scripts|---modelos------>| predictores: lgbm | lgbm_semillas | tcn | gru|
 | reports/oof (OOF)         |                 |   | chronos2 | ensamble (promedio en log)    |
 +------------+--------------+                 | respaldo: lgbm_sin_lags (si faltan lags)     |
              |                                | analogos: explicacion (dias parecidos)       |
              v                                +----------------------+-----------------------+
 +---------------------------+                                        |
 | MLflow (mlflow.db, mlruns)|   precalculado                         v
 | experimentos y run_id     |   reports/app (dias, analogos,   +--------------------------------+
 +---------------------------+     error_horizonte)  ---------->| APP Gradio (app/app.py)        |
                                   reports/monitoreo (diario,    | 6 pestanas: reproducir, clima, |
 OPERACION                           alarmas, politica) -------->| semana, simulador (produccion),|
 +---------------------------+                                   | dias parecidos, monitoreo      |
 | GitHub Actions: pytest    |                                   +----------------+---------------+
 | Model repo (Hugging Face) |---modelos al arrancar------------------------------+
 | Render: hosting de la app |<----------------------------------------------------+
 +---------------------------+
```

Lectura: el **modelo de evaluación** (todos los predictores) vive en el entorno de desarrollo y alimenta las pestañas 1 a 3 y 6; el **modelo de producción** (solo LightGBM y su respaldo sin lags) alimenta el simulador. El ensamble y Chronos-2 no están desplegados: sus predictores existen en `servicio` y se ofrecen en la app local cuando los archivos existen (`models/dl/tcn.pt`, etc.), y en el despliegue en Render (512 MB) no caben. El monitoreo y el explorador solo leen tablas precalculadas. CI reconstruye los modelos y corre las pruebas en cada `push` o PR a `main`.

Estructura del repositorio añadida en la Parte II: `app/` (Gradio y pestañas), `src/servicio.py`, `src/tracking.py`, `src/ensamble.py`, `src/analogos.py`, `src/monitoreo.py`, `src/clima.py`, `src/dl/` (datos, modelos, entrenamiento, embeddings, inferencia), `tests/`, notebooks 10 a 16, `reports/oof/`, `reports/parte2/`, `reports/app/`, `reports/monitoreo/` y `scripts/`.

---

## 9. Integración y defensa

- **Qué se congeló y cuándo.** La ficha 34 (fecha 2026-12-09, antes de cualquier métrica agregada del test de la Parte II) fijó el candidato de evaluación C y el modelo de producción LightGBM, con la regla de no agregar componentes, pesos ni ajustes después y de reportar tal cual si el test salía peor. El test confirmó la mejora.
- **Qué muestra la evaluación final (ficha 35).** Mejora el RMSLE, el RMSE, el MAE y el R², reduce el sesgo de subestimación y mejora el clima adverso (RMSLE 0.544 frente a 0.654 de la Parte I) y los fines de semana (0.279 frente a 0.334), pero sigue fallando en feriados (0.612 frente a 0.664, y sobreestima más: sesgo −0.141 frente a −0.088) y en eventos sin precedente. Los peores días de C son el 24 al 26 de diciembre (RMSLE 1.065, 0.899 y 0.836; predice 1.9 a 2.3 veces lo real), el 7 y el 23 de noviembre (0.710) y 9 de 184 días superan 0.6. En Sandy (30-oct, 11 horas registradas) C predice 1.70 veces lo real (LightGBM 1.46, Chronos-2 solo 3.12): el ensamble no mitiga el evento. Hora más difícil: las 3:00 (0.515 frente a 0.457 de LightGBM); más fáciles: 11:00 (0.196), 13:00 y 14:00.
- **Respaldo en el test:** 0 de 4 376 horas se quedaron sin ningún lag, así que el respaldo no actuó y no influye en la cifra; 105 horas tienen algún lag faltante.
- **Preparación de la defensa:** preguntas probables con respuesta breve en [`../docs/preguntas_defensa_parte2.md`](../docs/preguntas_defensa_parte2.md) (la Parte I está en `docs/preguntas_defensa.md`) y guion de demo de 5 minutos en [`../docs/guion_demo_parte2.md`](../docs/guion_demo_parte2.md).
- **Reproducibilidad.** `pytest` (con CI), `scripts/entrenar_evaluacion.py` y `scripts/entrenar_produccion.py` regeneran los modelos; `python scripts/predecir_test_S8_T2.py` se niega a repetir la pasada de test si el CSV ya existe; los notebooks 10 a 16 y las ejecuciones de MLflow reproducen cada cifra. La reproducción desde un clon limpio (tarea S8-T5) está pendiente en el plan.

---

## 10. Tabla de todos los modelos de la Parte II

Validación: `get_cv(gap=24)`, 7 300 filas, RMSLE media ± desviación entre folds. «Test» solo existe para los tres modelos de la evaluación final y sus componentes (descriptivo, sin respaldo salvo C).

| Familia | Modelo (ficha) | Validación | Cumple la regla | Test |
| :--- | :--- | :---: | :---: | :---: |
| LightGBM | lgbm, Parte I | 0.3732 ± 0.0566 | referencia | 0.3505 |
| LightGBM | lgbm_semillas (25) | 0.3684 ± 0.0564 | sí | 0.3468 |
| LightGBM | lgbm_xgb (25) | 0.3710 ± 0.0566 | sí por poco (IC incluye 0) | n/a |
| LightGBM | lgbm_optuna (26) | 0.3661 ± 0.0576 | sí | n/a |
| LightGBM | lgbm_optuna_semillas (26) | 0.3673 ± 0.0597 | sí | n/a |
| LightGBM | lgbm_sin_lags (32, respaldo) | 0.4562 ± 0.1905 | n/a | n/a |
| GRU | gru, sin año (27) | 0.4563 ± 0.1274 | no | n/a |
| GRU | gru_sin_hist (27) | 0.5392 ± 0.1593 | no | n/a |
| GRU | gru_con_yr (27) | 0.4190 ± 0.1321 | no | n/a |
| TCN | tcn (28) | 0.4031 ± 0.0956 | no | 0.3036 (componente) |
| TCN | tcn_sin_yr (28) | 0.4068 ± 0.0857 | no | n/a |
| Chronos-2 | chronos2 (29) | 0.4568 ± 0.0254 | no | 0.4389 (componente) |
| Chronos-2 | chronos2_sin_cov (29) | 0.4914 ± 0.0577 | no | n/a |
| Chronos-2 | chronos2_ctx336 (29) | 0.4934 ± 0.0469 | no | n/a |
| Ensamble | B lgbm_semillas + chronos2 (30) | 0.3565 ± 0.0372 | no (2 folds peor) | n/a |
| Ensamble | **C lgbm_semillas + chronos2 + tcn (30, 34)** | **0.3482 ± 0.0445** | **sí** | **0.3103** |
| Ensamble | D = C con pesos anidados (30) | 0.3476 ± 0.0453 | sí, sin ganancia | n/a |
| Ensamble | E lgbm_semillas + tcn (30) | 0.3669 ± 0.0699 | sí, no reemplaza a A | n/a |
| Análogos | analogos_calendario (32) | 0.5065 ± 0.1357 | no (vs lgbm_sin_lags) | n/a |
| Análogos | analogos_autoencoder (32) | 0.6986 ± 0.1412 | no | n/a |

RMSLE por fold de los modelos principales (f1 a f5):

| Modelo | f1 | f2 | f3 | f4 | f5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| lgbm | 0.3902 | 0.4311 | 0.4117 | 0.3412 | 0.2916 |
| lgbm_semillas | 0.3851 | 0.4287 | 0.4037 | 0.3372 | 0.2873 |
| gru_con_yr | 0.3729 | 0.4095 | 0.6445 | 0.3683 | 0.3000 |
| tcn | 0.3928 | 0.4317 | 0.5403 | 0.3738 | 0.2768 |
| chronos2 | 0.4557 | 0.4669 | 0.4777 | 0.4701 | 0.4136 |
| B (con chronos2) | 0.3675 | 0.4001 | 0.3606 | 0.3569 | 0.2973 |
| C (ensamble) | 0.3496 | 0.3902 | 0.3769 | 0.3491 | 0.2752 |

---

## 11. Limitaciones y trabajo futuro

**Limitaciones (todas están en las fichas):**

1. **El clima observado hace de pronóstico.** No hay pronósticos reales de 2012 en el dataset; el mejor caso favorece a los modelos con covariables (Chronos-2 y las redes). Con pronóstico real el margen del ensamble sería menor (no medido).
2. **Optimismo de la validación.** Los mismos 5 folds se reutilizaron para muchas decisiones; ninguno cubre julio ni agosto. Por eso la cifra honesta es la del test, y aun así es una sola muestra de seis meses de un año: el IC mide la variación entre días, no entre años.
3. **Brecha entre validación y test.** Todos los modelos salen mejor en el test que en la validación (−0.023 para LightGBM, −0.038 para C): el test es de alta demanda y no incluye el cambio de nivel de ene-mar de 2012. La explicación de por qué la brecha de C es mayor es una hipótesis.
4. **Sandy.** El evento extremo no se anticipa (C predice 1.70 veces lo real el 30-oct) ni dispara la alarma de error (exige 3 días).
5. **Navidad y feriados.** El 24 al 26 de diciembre C predice 1.9 a 2.3 veces lo real; en feriados el RMSLE es 0.612. Solo hay 21 feriados en el dataset.
6. **El ensamble no está desplegado.** Chronos-2 necesita el contexto del dataset y no puede pronosticar 2013, y el ensamble no cabe en 512 MB; el sistema en producción es LightGBM. La diferencia frente a LightGBM no se puede verificar sin datos posteriores a 2012.
7. **Escala y alcance.** La demanda es el total de la ciudad (no por estación) y a escala de 2012; datos de 2026 son unas 3.4 veces mayores (nota S5-T8), así que el modelo requiere reentrenamiento para cualquier uso actual.
8. **Banda del simulador.** Es el error típico por día de horizonte, no un intervalo de confianza; es simétrica aunque el sesgo medio sea −11 % (la versión asimétrica está pendiente).
9. **Monitoreo.** El umbral 0.475 se calibró con el propio test; el PSI no separa estacionalidad de deriva con 18 meses; el reentrenamiento mensual mejora solo 1.0 % y empeora en noviembre y diciembre.
10. **Alcance no cubierto.** El asistente RAG no se evaluó en calidad de redacción (solo la recuperación), sin GNN ni modelo por estación, y sin la reproducción desde un clon limpio (S8-T5) ni la URL pública de la demo.

**Trabajo futuro:** (a) pronósticos de clima reales para medir el efecto de reemplazar el observado; (b) un ensamble ligero desplegable (por ejemplo `lgbm_semillas` con una TCN pequeña, sin Chronos-2) y su verificación con datos de 2013; (c) banda asimétrica con cuantiles del error firmado; (d) variables de eventos y feriados para Navidad, y un manejo explícito de eventos extremos; (e) demanda por estación con un grafo (GNN) si se consiguen datos por estación; (f) evaluar el modelo con más de un año de test o con validación hacia adelante a más ventanas; (g) el asistente RAG de las fichas, con el LLM por decidir; (h) integrar datos recientes de Capital Bikeshare con reescalado de la demanda.

---

## Referencias

- Fanaee-T, H. y Gama, J. (2013). *Event labeling combining ensemble detectors and background knowledge*. Progress in Artificial Intelligence, doi:10.1007/s13748-013-0040-3.
- Cho, K. et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation (GRU).
- Guo, C. y Berkhahn, F. (2016). Entity embeddings of categorical variables.
- Bai, S., Kolter, J. Z. y Koltun, V. (2018). An empirical evaluation of generic convolutional and recurrent networks for sequence modeling (TCN). van den Oord, A. et al. (2016), WaveNet (dilataciones).
- Ansari, A. F. et al. (2025). Chronos-2: From univariate to universal forecasting.
- McInnes, L., Healy, J. y Melville, J. (2018). UMAP: Uniform manifold approximation and projection.
- Documentación de PyTorch, LightGBM, XGBoost, Optuna, scikit-learn, MLflow y Gradio (versiones fijadas en `requirements.txt`).

---

## Anexo A. Trazabilidad: ficha, `run_id` de MLflow y archivo

Las fichas 1 a 24 (Parte I) son anteriores al uso de MLflow; su referencia en MLflow es la ejecución `lgbm_final_parte1`. Los OOF están en `reports/oof/<modelo>.csv`.

| Ficha | Modelo o tema | `run_id` (MLflow) | Archivos |
| :-: | :--- | :--- | :--- |
| Parte I (ref.) | LightGBM final de la Parte I, 0.3732 ± 0.0566 (`parte2-validacion`) | `8337348ebdc8416a8ad6ba24d5258ab0` | `reports/oof/lgbm.csv`, `scripts/registrar_referencia_parte1.py` |
| 25 | lgbm_semillas | `65c899a02ade49c7a328d688d99128b8` | `reports/oof/lgbm_semillas.csv`, `notebooks/10_tracking_y_mejoras.ipynb`, `scripts/registrar_S5_T5.py` |
| 25 | lgbm_xgb | `e280920e4e464fb1b46c086f4d74001f` | `reports/oof/lgbm_xgb.csv` |
| 26 | lgbm_optuna | `c1b63f58f3a44df5bc64d7251517d142` | `reports/oof/lgbm_optuna.csv`, `reports/parte2/S5-T5_optuna.csv`, `reports/parte2/S5-T5_params.json` |
| 26 | lgbm_optuna_semillas | `f5867c4b3fa54a52a94fbab7673d4808` | `reports/oof/lgbm_optuna_semillas.csv` |
| 27 | gru | `beceecb407a04b9c9d92801c8bb15317` | `reports/oof/gru.csv`, `reports/parte2/S6-T2_detalle_gru.json`, `reports/parte2/S6-T2_params.json`, `notebooks/11_deep_learning.ipynb`, `src/dl/` |
| 27 | gru_sin_hist | `25d51c98520d4277b68338cc8d9832a8` | `reports/oof/gru_sin_hist.csv`, `reports/parte2/S6-T2_detalle_gru_sin_hist.json` |
| 27 | gru_con_yr | `1617236a6b204af88091ac34236af84f` | `reports/oof/gru_con_yr.csv`, `reports/parte2/S6-T2_detalle_gru_con_yr.json` |
| 28 | tcn | `c8a9abe72b69414e9714ff65fd587e9c` | `reports/oof/tcn.csv`, `reports/parte2/S6-T3_detalle_tcn.json`, `reports/parte2/S6-T3_params.json` |
| 28 | tcn_sin_yr | `05029a0df04d40ff974ab2a4663f6b7d` | `reports/oof/tcn_sin_yr.csv`, `reports/parte2/S6-T3_detalle_tcn_sin_yr.json` |
| 29 | chronos2 | `43d904ecebf24359a9a3cd6ba2cfccec` | `reports/oof/chronos2.csv`, `reports/parte2/S6-T4_params.json`, `notebooks/12_chronos.ipynb` |
| 29 | chronos2_sin_cov | `49737b5b1c4f4beda97b8c850446cfc3` | `reports/oof/chronos2_sin_cov.csv` |
| 29 | chronos2_ctx336 | `00bdd275c9d84f7baebec9094228524e` | `reports/oof/chronos2_ctx336.csv` |
| 30 | ensamble C | `f7d2e10589f642a698e5613748077e51` | `reports/oof/ensamble.csv`, `reports/parte2/S6-T5_params.json`, `reports/parte2/S6-T5_costo.json`, `src/ensamble.py` |
| 31 | embeddings_dia | `a5ce1e24f7104cab9db7de1fd11b7487` | `reports/parte2/embeddings_dia.csv`, `reports/parte2/embeddings_dia_aprendido.csv`, `reports/parte2/S6-T6_resumen.json`, `notebooks/13_embeddings.ipynb`, `src/dl/embeddings.py` |
| 32 | analogos_calendario | `eebb85350bb84d4dadec1a15adb4d364` | `reports/oof/analogos_calendario.csv`, `reports/app/analogos.csv`, `notebooks/14_dias_analogos.ipynb`, `src/analogos.py` |
| 32 | analogos_autoencoder | `1473acb6dadf429aa089d1264eaded50` | `reports/oof/analogos_autoencoder.csv` |
| 32 | lgbm_sin_lags | `cd290352024b4cfa97a91e088b4415b5` | `reports/oof/lgbm_sin_lags.csv` |
| 33 | monitoreo (`parte2-produccion`) | `74737190f5da425cba83b027788617f1` | `reports/monitoreo/diario.csv`, `alarmas.csv`, `umbrales.csv`, `politica_mensual.csv`, `notebooks/15_monitoreo.ipynb`, `src/monitoreo.py` |
| 34 | producción: LightGBM (S5-T6) | `86030eea91d84cc68e1466e39661077f` | `models/prod/lgbm.joblib` (fuera de Git), `scripts/entrenar_produccion.py` |
| 34 | candidato C (validación) | `f7d2e10589f642a698e5613748077e51` | (ficha 30) |
| 35 | test: ensamble C (`parte2-test-final`) | `2a2f44cc0cf04fabb0a5df2a926341e2` | `reports/parte2/S8-T2_predicciones_test.csv`, `reports/parte2/S8-T2_metricas.json`, `notebooks/16_evaluacion_final_parte2.ipynb`, `scripts/predecir_test_S8_T2.py`, `scripts/registrar_S8_T2.py` |
| 35 | test: lgbm_semillas | `99b89a50690a4dd5adb110f49a5549a3` | mismos archivos |
| 35 | test: lgbm (Parte I) | `7168fcc387ea425b9597d7cb40c7ab2a` | mismos archivos |

Fichas sin `run_id` propio: la 33 usa un único run para todo el replay; los `.joblib` y `.pt` de `models/` no están en Git y se regeneran con `scripts/entrenar_evaluacion.py`, `scripts/entrenar_produccion.py` y `scripts/entrenar_componentes.py`. Las figuras citadas están en `reports/parte2/figuras/`.
