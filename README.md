# Bike Sharing Demand — Proyecto Integrador, Partes I y II

Predicción de la demanda horaria de bicicletas compartidas (Capital Bikeshare, Washington D.C.) con regresión supervisada sobre datos tabulares con estructura temporal. Metodología CRISP-DM. Equipo: Joan Marcelo Riveros Soria, Alejandro Miguel Pardo Romano y Jose Andres Manzaneda Manzaneda.

- Plan metodológico: [`project_plan_crisp_dm.md`](docs/project_plan_crisp_dm.md) · Reparto de sprints: [`plan_sprints.md`](docs/plan_sprints.md) (Parte I) y [`plan_sprints_parte2.md`](docs/plan_sprints_parte2.md) (Parte II) · Registro de decisiones y pruebas: [`reports/decisiones.md`](reports/decisiones.md).
- **Parte II:** informe [`informe/informe_parte2.pdf`](informe/informe_parte2.pdf) (fuente: [`informe_parte2.md`](informe/informe_parte2.md)) · preguntas de defensa [`docs/preguntas_defensa_parte2.md`](docs/preguntas_defensa_parte2.md) · guion de demo [`docs/guion_demo_parte2.md`](docs/guion_demo_parte2.md) · despliegue en Render [`docs/despliegue_render.md`](docs/despliegue_render.md) · **URL de la demo:** <https://bike-sharing-demanda.onrender.com/>

## Resultado en una página

**Modelo final:** LightGBM (hiperparámetros de la ficha 4), entrenado sobre `log1p(demanda)`, con `lag_24`, `lag_168` y `lag_336` (la demanda de hace 1, 7 y 14 días a la misma hora). **Horizonte:** día siguiente, pronóstico emitido a las 00:00 (24 horas).

| Evaluación (RMSLE, menor es mejor) | Valor |
| :--- | :---: |
| Validación temporal, solo train (5 folds de `TimeSeriesSplit`) | 0.3732 ± 0.0566 |
| **Test (jul–dic 2012), una sola evaluación** | **0.3505** (RMSE 69.99 · MAE 43.11 · R² 0.8985) |
| Baseline (media por hora y tipo de día) en test | 0.5999 (el modelo final lo mejora 41.6 %) |

Lo que hay que saber antes de usarlo: tiende a **subestimar** la demanda (−6.9 % en el total diario), falla más en **clima adverso, feriados y madrugada**, y **depende de los lags**: sin ningún lag disponible predice un 85 % menos. Los lags no mejoraron a LightGBM en el test de verano (0.3463 sin lags frente a 0.3505), aunque sí ayudaron en la validación y en nov–dic. Detalle en las fichas 22 y 23.

## Resultado de la Parte II (deep learning, MLOps, recuperación y demo)

Se probaron GRU y TCN (PyTorch), Chronos-2 sin reentrenar, ensambles, embeddings, días análogos, monitoreo con política de actualización y una app con seis pestañas con modelos y un asistente. Todo bajo el mismo protocolo de validación temporal y registrado en MLflow; cada ficha (25 a 35) cita su `run_id`.

| Evaluación (RMSLE) | Validación | Test (jul–dic 2012, una sola vez) |
| :--- | :---: | :---: |
| LightGBM de la Parte I | 0.3732 | 0.3505 |
| LightGBM de 5 semillas | 0.3684 | 0.3468 |
| **Ensamble C** (LightGBM de 5 semillas + Chronos-2 + TCN) | 0.3482 | **0.3103** (RMSE 57.50 · MAE 35.56 · R² 0.9315) |

La diferencia del ensamble frente a la Parte I en test es −0.0401 con IC95 [−0.0502, −0.0304] (ficha 35). **Producción: LightGBM**, no el ensamble: Chronos-2 no puede pronosticar 2013 y el ensamble no cabe en 512 MB (ficha 34). Resultados negativos documentados: la GRU (0.4190 a 0.4563) y la TCN sola (0.4031) no superan a LightGBM en validación; los embeddings aprendidos no mejoraron los días análogos y los análogos no superan al LightGBM sin lags como respaldo (fichas 27, 28, 31 y 32). Limitaciones: clima observado como pronóstico, una sola muestra de seis meses, Navidad, feriados y Sandy. Detalle en el [informe de la Parte II](informe/informe_parte2.md).

## Datos

- Fuente: UCI *Bike Sharing Dataset* (`data/raw/hour.csv`, `data/raw/day.csv`). Descripción oficial en `data/raw/Readme.txt`.
- Cita obligatoria: Fanaee-T, H. y Gama, J. (2013), *Event labeling combining ensemble detectors and background knowledge*, Progress in Artificial Intelligence, doi:10.1007/s13748-013-0040-3.
- **Fecha de acceso al dataset: 17/10/2026.**
- 17 379 filas de 17 544 horas posibles (2011-01-01 a 2012-12-31); `load_data()` reindexa a la serie continua y deja el target en NaN en las 165 horas ausentes.
- Partición temporal: train hasta 2012-06-30 (13 128 horas; 13 003 con registro), test desde 2012-07-01 (4 416 horas; 4 376 con registro).

## Entorno

Python **3.13** (verificado con 3.13.11) y las versiones fijadas de `requirements.txt`. El AutoML es **FLAML** (PyCaret 3.3 exige Python ≤ 3.11).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt   # incluye torch solo CPU (--extra-index-url https://download.pytorch.org/whl/cpu)
python -c "import numpy, pandas, sklearn, matplotlib, seaborn, lightgbm, shap, umap, flaml, joblib, xgboost, torch, mlflow, gradio, optuna, pytest, huggingface_hub, chronos, sentence_transformers; print('ok')"
```

Los notebooks y scripts se ejecutan **desde la raíz del repositorio o desde `notebooks/`** (detectan la raíz buscando `config/config.py`). En Linux o macOS la activación es `source .venv/bin/activate`.

La instalación completa tarda unos 10 minutos en una conexión normal (verificada en S8-T5, `reports/fichas_pendientes/nota_S8-T5.md`); `pytest -m "not slow"` tarda menos de 1 minuto. Si ejecuta notebooks con `python -m nbconvert --execute` o `jupyter`, active antes el entorno (`.venv\Scripts\activate`): sin activarlo, un `jupyter` global del PATH puede usar otro kernel de Python.

## Cómo reproducir el proyecto

| Orden | Notebook | Qué hace | Tiempo aprox. |
| :---: | :--- | :--- | :---: |
| 1 | `01_eda_comprension_datos.ipynb` | EDA, calidad de datos, preprocesador paso a paso; genera `data/processed/` | 1 min |
| 2 | `02_no_supervisado.ipynb` | K-Means, GMM, PCA, UMAP (k = 4); genera `models/clustering_pardo.joblib` | 1–2 min |
| 3 | `03_modelado_supervisado.ipynb` | Baselines y LightGBM: ablaciones, tuning, Poisson, *smearing*, lags | ≈ 6 min (la búsqueda) |
| 4 | `03b_ridge.ipynb`, `03c_random_forest.ipynb` | Ridge/Lasso y Random Forest | 1–3 min |
| 5 | `04_automl_benchmark.ipynb` | AutoML con FLAML (2 × 300 s de presupuesto) | ≈ 11 min |
| 6 | `05_comparacion_y_errores.ipynb` | Tabla comparativa, residuos, errores por cluster, SHAP | 1–2 min |
| 7 | `06_horizonte_y_lags.ipynb` | Día vs semana: qué lags existen según el horizonte | 1–2 min |
| 8 | **`07_evaluacion_final_test.ipynb`** | Reentrena el modelo final, **evalúa en el test una vez**, genera `models/lgbm_final.joblib` | 1 min |
| 9 | `08_validacion_operativa.ipynb` | Ruido en el clima, backtest diario, métrica operativa, casos límite, deriva | 1–2 min |
| 10 | `09_demostracion_prediccion.ipynb` | Demostración ilustrativa de `predict.py`: dos días reales, escenario «mañana» sintético, caso sin historial y una semana día a día (carga el modelo del notebook 07; no lo regenera) | < 1 min |

**Informe técnico:** el PDF entregable está en [`informe/informe_tecnico.pdf`](informe/informe_tecnico.pdf). El texto fuente es `reports/joan/informe_tecnico.md` (junto a su versión Word, `informe_tecnico.docx`); el PDF y el Word se regeneran con `python scripts/exportar_informe.py` (solo Windows con Edge y Word instalados; no instala nada).

**Informe de la Parte II:** el texto fuente es `informe/informe_parte2.md`; el PDF `informe/informe_parte2.pdf` se generó con el mismo método de `scripts/exportar_informe.py` (Markdown a HTML con `mistune` y PDF con Edge), apuntando al archivo de la Parte II.

**Camino mínimo** para obtener el modelo final y su validación: ejecutar `07` y luego `08` (necesitan `data/raw/` y `reports/jose/automl_config.json`, que viaja con el repositorio). `models/` y `data/processed/` están en `.gitignore` y se regeneran con los notebooks.

## Uso del modelo final

Punto de entrada recomendado: la fachada `src/servicio.py` (la app y las pruebas solo importan este módulo). Reutiliza `src/predict.py`.

```python
from src.servicio import cargar_predictor, datos_dia, pronosticar_semana

predictor = cargar_predictor("lgbm", uso="evaluacion")   # "produccion" = entrenado con todo el dataset
d = datos_dia("2012-09-12")                              # pronóstico (clima real), historial previo, feriado y demanda real
pred = predictor.predecir_dia("2012-09-12", d["pronostico"], d["historial"], d["feriado"])
# pronosticar_semana(predictor, fecha_inicio, pronosticos, historial, feriados) encadena de 1 a 7 días
```

`predecir_dia` devuelve un DataFrame indexado por `fecha_hora` con `hr`, `prediccion` (bicicletas), `lags_faltantes` y `respaldo`. El modelo de evaluación (`models/lgbm_final.joblib`) se genera con el notebook 07; el de producción (`models/prod/lgbm.joblib`, todo el dataset hasta 2012-12-31) con `python scripts/entrenar_produccion.py`.

Uso directo de `src/predict.py`:

```python
from src.predict import cargar_modelo, predecir_dia

modelo = cargar_modelo()                                 # models/lgbm_final.joblib (se genera con el notebook 07)
pred = predecir_dia("2012-09-12", pronostico, historial_cnt, feriado=False, modelo=modelo)
```

- `pronostico`: DataFrame de 24 filas con `hr` (0–23), `weathersit` (1–4), `temp_c` (°C), `atemp_c` (°C), `hum_pct` (%) y `windspeed_kmh` (km/h).
- `historial_cnt`: Series horaria con la demanda observada **anterior** al día (se rechaza si incluye horas del día o posteriores).
- Devuelve un DataFrame con `prediccion` (bicicletas) y `lags_faltantes`. Si alguna hora no tiene ningún lag, emite un aviso: el modelo no es fiable en ese caso.

## Seguimiento de experimentos (MLflow)

Todo experimento de la Parte II se registra con `src/tracking.py`, el único módulo que habla con MLflow. El registro está en `mlflow.db` (SQLite) y los artefactos en `mlruns/`; ambos están fuera de Git. Para abrir la interfaz, desde la raíz: `mlflow ui --backend-store-uri sqlite:///mlflow.db`. La ejecución de referencia (LightGBM final, 0.3732) se registra con `python scripts/registrar_referencia_parte1.py`.

```python
from src.tracking import registrar_ejecucion
run_id = registrar_ejecucion("mi_modelo", "parte2-validacion",
                             tags={"tarea": "S5-T5", "ficha": "25", "modelo": "lgbm", "protocolo": "get_cv(gap=24)"},
                             params={"n_estimators": 524}, por_fold=por_fold)   # por_fold: salida de validar_temporal
```

### Predicciones fuera de muestra (OOF)

Todo modelo evaluado guarda `reports/oof/<modelo>.csv` (versionado en Git) con `fecha_hora, fold, y_true, pred, modelo`, y siempre sobre las **mismas 7 300 filas** de validación de `get_cv(gap=24)` (`filas_validacion`). Así las comparaciones, el bootstrap por días y los ensambles se hacen leyendo archivos. Para un pipeline de scikit-learn: `predicciones_oof(...)`; las redes y Chronos construyen su `DataFrame` sobre `filas_validacion` y lo pasan por `guardar_oof` (que llama a `validar_oof`). Se leen con `cargar_oof("lgbm")` y `metricas_oof(df)` da las métricas por fold para registrarlas con `registrar_ejecucion`. El OOF del modelo final se regenera con `python scripts/generar_oof_referencia.py`.

## Demo (Gradio)

La app (`app/app.py`) tiene **seis pestañas con modelos**: «Reproducir un día real», «Próxima semana», «Simulador: después del dataset» (modelo de producción), «¿Y si el clima cambia?», «Monitoreo» y «Días parecidos». Solo usa `src/servicio.py` y tablas precalculadas (`reports/app/`, `reports/monitoreo/`). Una séptima pestaña, «Asistente» (extra, S7-T5), responde preguntas sobre la documentación con búsqueda BM25 local (`src/rag/`) y, si el servicio tiene credenciales (`ANTHROPIC_API_KEY`, o credenciales de AWS para Amazon Bedrock), con redacción de Claude Haiku 5.5; sin clave funciona en modo «solo búsqueda». En local, con los modelos generados:

```bash
python scripts/entrenar_evaluacion.py                 # models/lgbm_final.joblib (el CI hace lo mismo)
python scripts/entrenar_produccion.py --sin-mlflow    # models/prod/lgbm.joblib
python scripts/entrenar_componentes.py                # opcional: lgbm_semillas, TCN, GRU y respaldo sin lags (ensamble en la app local)
python app/app.py                                     # abre http://127.0.0.1:7860
```

Chronos-2 (ensamble) se descarga de Hugging Face la primera vez (~456 MB). El guion de 5 minutos con plan B está en [`docs/guion_demo_parte2.md`](docs/guion_demo_parte2.md).

**Despliegue:** el Space de Hugging Face no se pudo crear (exigía plan PRO) y el profesor autorizó otro hosting; la app se despliega en **Render**, ver [`docs/despliegue_render.md`](docs/despliegue_render.md) (URL pública: pendiente). Los modelos se publican en un model repo de Hugging Face con `python scripts/publicar_hf.py modelos` (acepta `--dry-run`; requiere `hf auth login`); el repo es `JoanRiveros/bike-sharing-demand-modelos`.

## Pruebas

```bash
pytest -m "not slow"     # pruebas rápidas
pytest                   # incluye la lenta que reproduce el 0.3505 de la Parte I (necesita los modelos generados)
```

Para comprobar las cifras de la Parte II sin reentrenar redes: `reports/parte2/S8-T2_predicciones_test.csv` (versionado) permite recalcular el RMSLE de test (ensamble 0.3103, `lgbm_semillas` 0.3468, `lgbm` 0.3505) y el notebook `notebooks/16_evaluacion_final_parte2.ipynb` regenera las figuras `16_*.png` en menos de 1 minuto. El MLflow (`mlflow.db`, `mlruns/`) no está en el repositorio.

GitHub Actions (`.github/workflows/pruebas.yml`) regenera los modelos y corre `pytest` en cada push o PR a `main`.

## Notebooks de la Parte II

| Notebook | Qué hace | Ficha |
| :--- | :--- | :---: |
| `10_tracking_y_mejoras.ipynb` | MLflow, LightGBM de 5 semillas, XGBoost y Optuna | 25, 26 |
| `11_deep_learning.ipynb` | GRU, TCN y ensambles sobre los OOF | 27, 28, 30 |
| `12_chronos.ipynb` | Chronos-2 sin reentrenar | 29 |
| `13_embeddings.ipynb` | Embeddings de entidad y del día, clustering | 31 |
| `14_dias_analogos.ipynb` | Días análogos como respaldo | 32 |
| `15_monitoreo.ipynb` | Monitoreo, alarmas y reentrenamiento mensual | 33 |
| `16_evaluacion_final_parte2.ipynb` | Evaluación única en test del candidato congelado | 35 |

## Estructura

```text
bike-sharing-ml/
├── config/            # CONFIG central (RANDOM_STATE = 42, rutas, validación, modelo final)
├── data/raw/          # hour.csv, day.csv originales (no se modifican)
├── data/processed/    # train/test generados (ignorado por git)
├── notebooks/         # 01 a 09 (Parte I) y 10 a 16 (Parte II)
├── app/               # app Gradio (app.py y pestanas/) y descarga de modelos
├── tests/             # pytest (CI en .github/workflows/pruebas.yml)
├── src/
│   ├── data_loader.py # load_data, temporal_split, separar_xy
│   ├── features.py    # build_preprocessor, agregar_lags
│   ├── evaluate.py    # rmsle, rmse, mae, r2, evaluar_pipeline, get_cv, validar_temporal
│   ├── lineales.py    # preprocesador de los modelos lineales (Pardo)
│   ├── clustering.py  # K-Means sobre las horas (Pardo)
│   ├── predict.py     # inferencia de punta a punta del modelo final
│   ├── servicio.py    # fachada de inferencia (predictores, respaldo, semana encadenada)
│   ├── tracking.py    # registro en MLflow
│   ├── ensamble.py    # promedio en escala log
│   ├── analogos.py    # días análogos (kNN coseno)
│   ├── monitoreo.py   # métricas diarias, PSI y alarmas
│   ├── clima.py       # plantillas y curva diurna del simulador
│   └── dl/            # datos secuenciales, GRU, TCN, entrenamiento y embeddings
├── models/            # artefactos .joblib (ignorado por git)
├── informe/
│   ├── informe_tecnico.pdf  # informe técnico de la Parte I
│   ├── informe_parte2.md    # informe de la Parte II (fuente)
│   └── informe_parte2.pdf   # informe de la Parte II
├── scripts/
│   └── exportar_informe.py  # genera el PDF y el Word del informe
├── docs/
│   ├── project_plan_crisp_dm.md  # plan metodológico (CRISP-DM)
│   ├── plan_sprints.md           # reparto de sprints y reglas del equipo
│   ├── preguntas_defensa.md      # preparación de la defensa oral (Parte I)
│   ├── preguntas_defensa_parte2.md  # preguntas de la defensa de la Parte II
│   ├── guion_demo_parte2.md      # guion de demo de 5 minutos
│   ├── plan_sprints_parte2.md    # plan de los Sprints 5 a 8
│   ├── despliegue_render.md      # guía de despliegue en Render
│   └── sprints/                  # resúmenes de cada sprint y notas de investigación
├── reports/
│   ├── decisiones.md      # fichas de decisión (todo lo probado fuera de los labs)
│   ├── joan/              # texto fuente del informe (.md y .docx), figuras y predicciones del test
│   ├── pardo/             # figuras del modelo lineal y del clustering
│   ├── jose/              # resultados de Random Forest y AutoML, y figuras
│   ├── oof/               # predicciones fuera de muestra por modelo (contrato OOF)
│   ├── parte2/            # métricas JSON, embeddings y figuras/ de la Parte II
│   ├── app/               # tablas precalculadas para la app
│   └── monitoreo/         # salidas de la simulación diaria
├── requirements.txt
└── README.md
```

## Contrato de importación

```python
from config.config import CONFIG
from src.data_loader import load_data, temporal_split, separar_xy
from src.features import build_preprocessor, agregar_lags
from src.evaluate import rmsle, evaluar_pipeline, get_cv, validar_temporal
```

## Reglas del proyecto (control de fuga de datos)

- `RANDOM_STATE = 42`; `Pipeline` + `ColumnTransformer`; **sin K-Fold aleatorio** (siempre `TimeSeriesSplit`, ventana expansiva).
- Todo ajuste (escalado, categorías, imputación, clusters, modelos) usa solo train y ocurre dentro del pipeline.
- `casual`, `registered`, `instant` y `dteday` crudo nunca son entradas; los lags solo miran el pasado.
- El test (jul–dic 2012) no se usó para decidir nada: el modelo final se fijó con la validación (fichas 20 y 21) y se evaluó una sola vez (ficha 22).
- Todo lo probado fuera de los labs se registra en `reports/decisiones.md` con su resultado, aunque no mejorara.

## Limitaciones

1. Demanda total de la ciudad por hora; no sirve para decisiones por estación.
2. El modelo con lags necesita el historial reciente completo; sin él, subestima de forma severa.
3. Los puntajes de validación y del tuning son algo optimistas (hiperparámetros elegidos sobre los mismos folds); ningún fold de validación cubría julio ni agosto.
4. Las pruebas de ruido en el clima usan niveles de referencia no calibrados con pronósticos reales.
5. El crecimiento de la demanda en 2012 (+74 % en ene–jun frente a 2011) obliga a reentrenar con datos recientes; el modelo se entrenó solo con 2011 y la primera mitad de 2012.

## Siguientes pasos

La Parte II está resumida arriba y detallada en el [informe](informe/informe_parte2.md); su sección 11 lista las limitaciones y el trabajo futuro (pronósticos de clima reales, un ensamble desplegable, banda asimétrica en el simulador, eventos y feriados, demanda por estación y el asistente RAG, que quedó como extra sin implementar). Las decisiones y el plan de los Sprints 5 a 8 están en [`docs/plan_sprints_parte2.md`](docs/plan_sprints_parte2.md). Para el plan que se trazó al cerrar la Parte I, ver la sección 13 de `reports/joan/informe_tecnico.md`.
