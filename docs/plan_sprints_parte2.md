# Plan de Sprints: Parte II (Deep Learning, MLOps, recuperación y demo integrada)

Continuación de [`plan_sprints.md`](plan_sprints.md) (Parte I, Sprints 0 a 4). Este plan cubre los Sprints 5 a 8.
Las tareas **no se asignan por persona**: cada quien toma la siguiente tarea libre de la tabla de estado (§9), respetando sus dependencias.
Fechas de cada sprint: **[completar con el grupo]**.

---

## 0. Cómo usar este documento

Antes de empezar **cualquier** tarea, lea las secciones 1, 2 y 3. Son la base que evita que cada quien haga algo distinto por su cuenta.

1. **Tome una tarea por su identificador** (por ejemplo `S6-T2`) y márquela «en curso» en la tabla de estado (§9) con su nombre, en un commit pequeño o avisando al grupo.
2. **Haga solo lo que la tarea pide.** Si cree que hace falta algo más (otra arquitectura, otra librería, cambiar un contrato), no lo haga directamente: escríbalo como propuesta en la ficha de la tarea o avise al grupo.
3. **No cambie contratos (§3) ni valores de `CONFIG` sin una ficha de decisión** que lo justifique con la validación.
4. **No toque el test (jul-dic 2012)** salvo en la tarea `S8-T2` y en las tareas que lo usan como simulación de operación (monitoreo, demo), donde nunca se elige nada con él.
5. **Todo experimento se registra en MLflow** (§3.4) y, si es algo nuevo, en una ficha de `reports/decisiones.md` (desde la ficha 25), aunque no mejore.
6. **Antes de abrir un PR:** `pytest` en verde, la tarea cumple su «hecho cuando» y la tabla de estado está actualizada.
7. **Agentes de IA:** trabajen en una rama propia, no refactoricen archivos que la tarea no menciona, no instalen librerías fuera de `requirements.txt` sin la tarea `S5-T1` o una ficha, y terminen con un resumen de qué cambió, qué se midió y qué quedó pendiente.

---

## 1. Decisiones de la Parte II (por punto de la rúbrica)

Estas decisiones se tomaron antes de empezar y son el marco de todas las tareas. Cambiarlas requiere ficha y acuerdo del grupo.

| Punto de la rúbrica | Qué usamos | Qué no usamos y por qué |
| :--- | :--- | :--- |
| **Deep Learning apropiado al problema** | **GRU en PyTorch** (modelo principal): lee las últimas 336 h de demanda y el clima y calendario de las 24 h a pronosticar, y predice las 24 h a la vez. **TCN (CNN 1D)** como segunda arquitectura. **Chronos-2** (transformer preentrenado, Hugging Face) como benchmark sin reentrenar. Modelo final: **ensamble** si cumple la regla de adopción. | **GNN:** no hay grafo de estaciones (la demanda es total de la ciudad); queda como trabajo futuro. **Transformer entrenado desde cero:** pocos datos (unos 540 días de train). **Tokenizadores:** solo en el asistente RAG. |
| **Embeddings y representaciones avanzadas** | **Embeddings de entidad** (`hr`, `weekday`, `weathersit`, `hr_workingday`) dentro de la red. **Embedding del día** (estado oculto de la GRU o autoencoder; se elige el que dé mejores días análogos). Clustering con esos embeddings frente a K-Means (silueta 0.18). | One-Hot como representación final (queda como referencia). |
| **MLOps: tracking, versionado e inferencia** | **MLflow** local (ejecuciones, métricas por fold, modelos, registry). Hash de datos registrado en cada ejecución. **Fachada de inferencia** `src/servicio.py` sobre `src/predict.py`. **pytest + GitHub Actions**. Modelos publicados en un **model repo de Hugging Face** con *model card*. | DVC (los datos son dos CSV fijos; basta el hash). API FastAPI separada (la app Gradio llama a la fachada directamente). |
| **RAG o recuperación semántica/visual** | **Núcleo: días análogos** (kNN sobre el vector del día conocido a las 00:00; respaldo cuando faltan lags y explicación). **Explorador de días parecidos** con filtros (descriptivo). **Extra: asistente RAG** sobre el informe y las fichas, con cita de la ficha de origen. | Recuperación visual: el dataset no tiene imágenes. |
| **Demo del sistema integrado** | **App Gradio** (`app/app.py`), probada en local y publicada en un **Space de Hugging Face**. Siete pestañas (§5). | Streamlit (en Hugging Face ya no es SDK nativo; exige Docker). |
| **Monitoreo y política de actualización** | Métricas diarias (RMSLE, % de horas con subestimación > 20 %, PSI de la demanda y de los lags, lags faltantes), alarmas y **reentrenamiento mensual**, simulados día a día sobre el test. Respaldo con días análogos cuando falta historial. | Herramientas externas de monitoreo (Evidently, etc.): se implementa en `src/monitoreo.py` para que sea explicable. |
| **Integración y defensa final** | Candidato elegido solo con validación; **una** evaluación final en test; informe de la Parte II; Space y model repo públicos; guion de demo. | Elegir o ajustar algo mirando el test. |

**Resultados previos que motivan el plan** (prueba rápida del 09/12/2026, protocolo de la ficha 21; se formaliza en `S5-T5`):

| Variante | RMSLE validación | Frente a la base 0.3732 | Regla de adopción |
| :--- | :---: | :---: | :---: |
| LightGBM promediando 5 semillas (bagging 0.8) | 0.3684 | +0.0048, ningún fold peor | Cumple |
| Ensamble LightGBM + XGBoost | 0.3710 | +0.0021, 1 fold peor | Cumple (justo) |
| `casual` y `registered` por separado | 0.3768 | −0.0036 | No |
| Historial resumido (media 7 días, ayer, nivel 28 días) | 0.3873 | −0.0141 | No |
| Pesos por recencia | 0.3784 | −0.0053 | No |
| Target relativo al nivel de 28 días | 0.4224 | −0.0493 | No |

Lectura: lo que mejora es **reducir la varianza** (promediar modelos distintos). Por eso la estrategia es un ensamble de LightGBM y la mejor red. Estas cifras usan folds ya muy usados: son algo optimistas.

---

## 2. Reglas que no se negocian

Se heredan de la Parte I (`plan_sprints.md` §2) y se agregan las de esta etapa.

### 2.1 Protocolo de evaluación (igual para todos los modelos)
- **Validación:** `get_cv(gap=24)` sobre las filas de train con target (13 003 horas, hasta 2012-06-30). 5 folds, `TimeSeriesSplit` expansivo. **Nunca K-Fold aleatorio.**
- **Métrica principal:** RMSLE en bicicletas, por fold, con media y desviación. Métricas secundarias: RMSE, MAE, R².
- **Horizonte:** día siguiente, pronóstico emitido a las 00:00 (24 h). Lags disponibles: `lag_24`, `lag_168`, `lag_336`. El clima de las 24 h se toma como «pronóstico» (es el observado, igual que en la Parte I).
- **Comparación:** contra el LightGBM final (0.3732 ± 0.0566; por fold 0.3902, 0.4311, 0.4117, 0.3412, 0.2916) **con las mismas filas de validación** (contrato OOF, §3.3).
- **Regla de adopción** (`CONFIG["regla_adopcion"]`): mejora media ≥ 0.002 y peor en ≤ 1 fold.

### 2.2 Control de fuga de datos
- Todo ajuste (escalado, encoders, embeddings, índices kNN, PSI) se aprende **solo con el train del fold** o del período anterior al día consultado.
- `casual`, `registered`, `instant` y `dteday` crudo **nunca son entradas** de un modelo predictivo. Sí se pueden **mostrar** en el explorador de la app (descriptivo).
- Las ventanas de historial de la red y el vector del día para los análogos usan **solo información disponible a las 00:00** del día pronosticado.
- **Early stopping** de las redes: con el último 10 % cronológico del train del fold, **nunca** con el fold de validación.

### 2.3 El test (jul-dic 2012)
- Ya se usó una vez en la Parte I (0.3505). En la Parte II se evalúa **una sola vez más**, en `S8-T2`, con el candidato congelado en `S8-T1`. Se reporta junto al 0.3505.
- El monitoreo (`S7-T3`) y la demo reproducen días del test para **simular operación**; esos resultados no se usan para elegir modelos ni hiperparámetros.

### 2.4 Dos modelos, dos usos
| Modelo | Entrenado con | Para qué |
| :--- | :--- | :--- |
| **Modelo de evaluación** | Train (hasta 2012-06-30) | Validación, evaluación final en test, monitoreo simulado, pestañas «Reproducir un día real», «¿Y si el clima cambia?» y «Próxima semana» (días del test, nunca vistos). |
| **Modelo de producción** | Todo el dataset (hasta 2012-12-31), misma configuración | Pestaña «Simulador: después del dataset». Es la aplicación de la política de reentrenamiento. |

Nunca se usa el modelo de producción para mostrar «predicción frente a lo real» en días de 2012: ya los vio.

### 2.5 Dependencias y entorno
- Python **3.13** y versiones fijadas en `requirements.txt`. Una librería nueva solo entra por `S5-T1` o por una ficha que explique por qué hace falta.
- El Space usa un `requirements-space.txt` mínimo (sin FLAML, SHAP, UMAP ni MLflow).

### 2.6 Git
- Ramas por tarea: `parte2/S6-T2-gru` (identificador y nombre corto). PR a `main` con revisión de otra persona del grupo cuando esté disponible.
- No editar en la misma rama archivos de otra tarea en curso. Si dos tareas necesitan el mismo archivo, la que llegó primero lo cambia y la otra espera o se coordina.
- `models/`, `mlruns/` y `data/processed/` siguen fuera de Git. Los modelos que se muestran se publican en Hugging Face (`S8-T3`).

---

## 3. Arquitectura y contratos

### 3.1 Estructura nueva del repositorio
```text
bike-sharing-ml/
├── app/
│   ├── app.py                 # Gradio: arma las pestañas; no tiene lógica de modelos
│   ├── pestanas/              # un módulo por pestaña (reproducir.py, escenario.py, semana.py, simulador.py, parecidos.py, monitoreo.py, asistente.py)
│   └── README.md              # cabecera YAML del Space (sdk: gradio) y descripción
├── src/
│   ├── predict.py             # (existe) validación de entrada y predecir_dia del LightGBM
│   ├── servicio.py            # FACHADA única de inferencia para la app y las pruebas
│   ├── tracking.py            # ayuda para registrar ejecuciones en MLflow
│   ├── ensamble.py            # promedio en escala log de varios predictores
│   ├── analogos.py            # vector del día, índice kNN y predicción de respaldo
│   ├── monitoreo.py           # métricas diarias, PSI, alarmas y simulación de la política
│   ├── clima.py               # plantillas de clima y curva diurna para el simulador
│   ├── dl/
│   │   ├── datos.py           # ventanas (historial 336 h + futuro 24 h) y escalado por fold
│   │   ├── modelos.py         # GRU, TCN (y autoencoder si se usa)
│   │   └── entrenar.py        # bucle de entrenamiento, early stopping, semillas
│   └── rag/                   # (extra) corpus, índice y respuesta con cita
├── tests/                     # pytest (§4, S5-T4)
├── notebooks/                 # 10 a 16 (§4)
├── reports/
│   ├── oof/                   # predicciones fuera de muestra por modelo (contrato §3.3)
│   ├── monitoreo/             # salidas de la simulación diaria (las lee la app)
│   ├── app/                   # tablas precalculadas para la app (dias.csv, etc.)
│   └── parte2/figuras/        # figuras de la Parte II
├── requirements.txt
└── requirements-space.txt
```
Numeración de notebooks: `10_tracking_y_mejoras`, `11_deep_learning`, `12_chronos`, `13_embeddings`, `14_dias_analogos`, `15_monitoreo`, `16_evaluacion_final_parte2`.

### 3.2 Contrato de predictores (`src/servicio.py`)
Todo modelo que vaya a la app o al ensamble expone la misma interfaz. La app **solo** importa `src/servicio.py`.

```python
class Predictor:
    nombre: str                     # "lgbm", "lgbm_semillas", "gru", "tcn", "chronos2", "ensamble", "analogos"
    def predecir_dia(self, fecha, pronostico: pd.DataFrame, historial_cnt: pd.Series,
                     feriado: bool) -> pd.DataFrame: ...
        # devuelve 24 filas: hr, prediccion (bicis, >= 0), lags_faltantes

def cargar_predictor(nombre: str, uso: str = "evaluacion") -> Predictor     # uso: "evaluacion" | "produccion"
def pronosticar_semana(predictor, fecha_inicio, pronosticos: list, historial_cnt, feriados) -> pd.DataFrame
    # encadena 7 días: el día k usa como historial la predicción de los días anteriores
```
- `pronostico` e `historial_cnt` tienen **el mismo esquema y las mismas validaciones** que `src/predict.py` (columnas `hr`, `weathersit`, `temp_c`, `atemp_c`, `hum_pct`, `windspeed_kmh`; historial estrictamente anterior al día). No se duplica la validación: se reutiliza `validar_pronostico`.
- Si faltan todos los lags de una hora, `servicio` usa el predictor `analogos` como respaldo (desde `S7-T1`) y lo indica en una columna `respaldo`.

### 3.3 Contrato de predicciones fuera de muestra (OOF)
Cada modelo evaluado guarda `reports/oof/<modelo>.csv` con columnas:
`fecha_hora, fold, y_true, pred, modelo`.
- Las filas son exactamente las de validación de `get_cv(gap=24)` sobre las 13 003 horas de train. Una prueba (`tests/test_oof.py`) verifica que todos los OOF tengan las mismas filas.
- Con estos archivos se hacen la tabla comparativa, el bootstrap por días y los ensambles, sin reentrenar.
- Los pesos de un ensamble **no se ajustan** sobre estos OOF (sería optimista): se usa el promedio simple en escala log, salvo que una ficha justifique otra cosa con validación anidada.

### 3.4 Convenciones de MLflow (`src/tracking.py`)
- Tracking local con **backend SQLite**: `sqlite:///mlflow.db` en la raíz del repo, y los artefactos en `mlruns/`. Decisión del PO tras S5-T1: MLflow 3.18 deshabilita por defecto el tracking en carpeta. `mlflow.db` y `mlruns/` van en `.gitignore`. El URI se define en un solo lugar (`src/tracking.py`), nunca en cada notebook. Experimentos: `parte2-validacion`, `parte2-test-final`, `parte2-produccion`.
- Cada ejecución registra:
  - **Tags obligatorios:** `tarea` (p. ej. `S6-T2`), `ficha` (número o `ninguna`), `modelo`, `protocolo` (`get_cv(gap=24)`), `datos_sha256` (hash de `hour.csv`), `git_commit`.
  - **Parámetros:** todos los hiperparámetros y semillas.
  - **Métricas:** `rmsle_media`, `rmsle_std`, `rmsle_fold_1` a `rmsle_fold_5`, `rmse_media`, `mae_media` y `r2_media`; las métricas del test llevan el prefijo `test_` (por ejemplo `test_rmsle`).
  - **Artefactos:** el OOF (§3.3) y, si corresponde, el modelo.
- Cada ficha nueva cita el `run_id`. Objetivo de la rúbrica: cualquier cifra del informe se reproduce desde un `run_id`.
- Registry: modelo `bike-demand` con alias `evaluacion` y `produccion`.

### 3.5 Hugging Face
- **Model repo** `<cuenta>/bike-sharing-demand-modelos`: modelos de evaluación y producción, `model_card` (datos, protocolo, métricas, limitaciones, cita de Fanaee-T y Gama 2013).
- **Space** `<cuenta>/bike-sharing-demand` con SDK **Gradio**. Descarga los modelos del model repo con `huggingface_hub` y lee las tablas precalculadas de `reports/app/` y `reports/monitoreo/`.
- La app **no entrena nada** ni corre simulaciones pesadas en vivo: todo lo costoso se precalcula en los notebooks.
- Pendiente: qué cuenta u organización es dueña, y confirmar la licencia del dataset de UCI antes de subir `hour.csv` al Space.

---

## 4. Sprints

Cada tarea indica: qué hacer, archivos que toca, de qué depende y cuándo está hecha. Tamaño aproximado: **S** (menos de medio día), **M** (un día), **L** (más de un día).

### Sprint 5: Base (MLOps, contratos, mejoras rápidas y esqueleto de la app)

**Objetivo:** que todas las tareas siguientes tengan dónde enchufarse: entorno, registro, contrato OOF, fachada de inferencia, pruebas y una app mínima publicada.

| ID | Tarea | Archivos | Depende de | Tamaño |
| :--- | :--- | :--- | :--- | :---: |
| S5-T1 | **Entorno.** Instalar y verificar en Python 3.13: `torch` (CPU), `mlflow`, `gradio`, `optuna`, `pytest`, `huggingface_hub`, `chronos-forecasting`, `sentence-transformers`. Fijar versiones en `requirements.txt` y crear `requirements-space.txt`. Si alguna no instala, ficha con el plan B. | `requirements*.txt`, `README.md` | — | S |
| S5-T2 | **Tracking.** `src/tracking.py` con `registrar_ejecucion(...)` según §3.4. Registrar como referencia el LightGBM final (0.3732). | `src/tracking.py` | S5-T1 | S |
| S5-T3 | **Contrato OOF.** Función `predicciones_oof(...)` en `src/evaluate.py` y `reports/oof/lgbm.csv` del modelo final. Prueba de que las filas coinciden. | `src/evaluate.py`, `reports/oof/`, `tests/test_oof.py` | S5-T2 | S |
| S5-T4 | **Pruebas y CI.** `tests/` para `data_loader` (17 544 horas, partición), `features` (los lags miran solo el pasado), `predict` (rechaza entradas inválidas, devuelve 24 filas), `servicio` y una prueba lenta que reproduzca el 0.3505. GitHub Actions con las pruebas rápidas. | `tests/`, `.github/workflows/` | S5-T6 para la parte de `servicio` | M |
| S5-T5 | **Mejoras rápidas** (notebook 10): LightGBM con 5 semillas, ensamble con XGBoost y **retuning con lags** con Optuna (presupuesto fijo, p. ej. 60 pruebas, mismos folds; avisar el optimismo). Fichas 25 y 26 con `run_id`. Lo que cumpla la regla pasa a ser el candidato «LightGBM v2». | `notebooks/10_tracking_y_mejoras.ipynb`, `reports/oof/`, `reports/decisiones.md` | S5-T2, S5-T3 | M |
| S5-T6 | **Fachada de inferencia** `src/servicio.py` según §3.2, con el predictor `lgbm` y `pronosticar_semana`. Entrenar el **modelo de producción** (hasta 2012-12-31) y guardarlo. | `src/servicio.py`, `models/` | S5-T2 | M |
| S5-T7 | **Esqueleto de la app.** `app/app.py` con las pestañas «Reproducir un día real» y «¿Y si el clima cambia?» usando `servicio`. Publicar ya el Space (privado si se prefiere) para descubrir temprano los problemas de despliegue. | `app/`, `requirements-space.txt` | S5-T6 | M |
| S5-T8 | **(Extra) Factibilidad de datos recientes.** Máximo 2 horas: ¿se pueden agregar por hora los viajes de Capital Bikeshare de un mes reciente y obtener su clima de Open-Meteo? Nota corta con la respuesta; no se integra nada todavía. | `docs/sprints/` | — | S |

**Hecho cuando:** `pytest` pasa en CI; el LightGBM final está en MLflow con su OOF; `servicio.cargar_predictor("lgbm")` funciona con los dos usos; el Space abre y muestra las dos primeras pestañas; las fichas 25-26 están escritas.

**Qué no hacer en este sprint:** no empezar redes neuronales antes de que existan el contrato OOF y el tracking; no cambiar el modelo final de la Parte I (el candidato nuevo se decide en `S8-T1`).

### Sprint 6: Deep Learning y embeddings

**Objetivo:** comparar GRU, TCN y Chronos-2 con LightGBM bajo el mismo protocolo, y obtener los embeddings que usará la recuperación.

| ID | Tarea | Archivos | Depende de | Tamaño |
| :--- | :--- | :--- | :--- | :---: |
| S6-T1 | **Datos secuenciales.** Una muestra por día emitido a las 00:00: historial de 336 h (`log1p(cnt)` y una máscara de horas faltantes), futuro de 24 h (clima y calendario) y objetivo de 24 h (`log1p`). Escalado ajustado solo con el train del fold. Las muestras de validación deben cubrir exactamente las filas del contrato OOF. `assert` de no fuga. | `src/dl/datos.py`, `tests/test_dl_datos.py` | S5-T3 | M |
| S6-T2 | **GRU.** Embeddings de entidad para las categóricas; codificador GRU del historial; cabeza que combina el estado oculto con el clima futuro y sale con 24 valores. Pérdida MSE sobre `log1p` (equivale a optimizar RMSLE). Early stopping según §2.2. 3 semillas; reportar la media. CPU. OOF y registro en MLflow. Ficha 27. | `src/dl/modelos.py`, `src/dl/entrenar.py`, `notebooks/11_deep_learning.ipynb` | S6-T1 | L |
| S6-T3 | **TCN** con los mismos datos, entrenamiento y reporte que la GRU. Ficha 28. | mismos de S6-T2 | S6-T1 (y el bucle de S6-T2) | M |
| S6-T4 | **Chronos-2 sin reentrenar** sobre los mismos días de validación, con el clima y el calendario como covariables futuras. OOF, tiempo de inferencia en CPU y ficha 29. | `notebooks/12_chronos.ipynb` | S5-T3 | M |
| S6-T5 | **Ensamble** (`src/ensamble.py`): promedio en escala log de los predictores que aporten. Comparar contra LightGBM y LightGBM v2 con bootstrap por días sobre los OOF. Ficha 30. | `src/ensamble.py`, notebook 11 | S6-T2, S6-T3, S6-T4, S5-T5 | S |
| S6-T6 | **Embeddings** (notebook 13): extraer los embeddings de entidad de la GRU y visualizarlos con UMAP; embedding del día (estado oculto de la GRU frente a un autoencoder); clustering con esos vectores frente a K-Means (silueta 0.18). Exportar el embedding elegido de cada día con su fecha. Ficha 31. | `notebooks/13_embeddings.ipynb`, `models/` | S6-T2 | M |
| S6-T7 | **App:** agregar las curvas de GRU, TCN y ensamble en «Reproducir un día real» y crear la pestaña «Próxima semana» (reproducción de 7 días del test frente a lo real). Guardar el error por día de horizonte (para la banda de incertidumbre del simulador). | `app/pestanas/`, `src/servicio.py` | S6-T5 | M |

**Detalles a tomar en cuenta:**
- Con unos 540 días de train, la red puede no superar a LightGBM. Es un resultado válido: se documenta igual y la red puede aportar dentro del ensamble.
- Si se quiere más muestras (por ejemplo emitir a varias horas del día), eso cambia el horizonte: se propone en una ficha, no se hace directamente.
- Fijar `torch.manual_seed`, `numpy` y `random` con las semillas registradas; reportar la variación entre semillas.

**Hecho cuando:** GRU, TCN y Chronos-2 tienen OOF y ejecución en MLflow con RMSLE por fold; existe la tabla comparativa contra LightGBM; está decidido qué entra al ensamble; existe el embedding del día exportado; la app muestra los modelos nuevos.

### Sprint 7: Recuperación, monitoreo y simulador

**Objetivo:** completar las pestañas de días parecidos, monitoreo, simulador y (extra) asistente.

| ID | Tarea | Archivos | Depende de | Tamaño |
| :--- | :--- | :--- | :--- | :---: |
| S7-T1 | **Días análogos para predecir.** Vector del día con lo conocido a las 00:00 (clima de 24 h, calendario, demanda de los días previos o embedding de S6-T6). `NearestNeighbors` con distancia coseno y k entre 5 y 10, buscando **solo en días anteriores**. Predicción: perfil medio de los análogos reescalado al nivel reciente. Evaluar como respaldo en el escenario «sin ningún lag» frente al LightGBM sin lags (0.4549). Integrar en `servicio` como respaldo. Ficha 32. | `src/analogos.py`, `notebooks/14_dias_analogos.ipynb` | S6-T6 | M |
| S7-T2 | **Explorador de días parecidos** (pestaña). Tabla precalculada `reports/app/dias.csv` (total, curva de 24 h, % casuales y registrados, clima medio, temperatura, humedad, viento, tipo de día). Filtros: tipo de día (laboral, fin de semana, feriado), estación, mes, año, clima y rango de temperatura. Rankings de más y menos demanda. Día de referencia con sus 5 más parecidos: curvas superpuestas y tabla de diferencias. Selector «parecidos en demanda» (descriptivo) frente a «parecidos en condiciones» (S7-T1). Avisar que solo hay 21 feriados. | `app/pestanas/parecidos.py`, `reports/app/` | S5-T7 (y S7-T1 para el segundo modo) | M |
| S7-T3 | **Monitoreo y política** (notebook 15). Reproducir el test día por día con el modelo de evaluación. Métricas diarias: RMSLE, % de horas con subestimación > 20 %, PSI de la demanda y de los lags (cortes por deciles de train), lags faltantes. Alarmas iniciales: PSI > 0.25 sostenido o varios días seguidos con RMSLE diario > 0.475 (P90 de la Parte I); se calibran y se documentan. Simular el reentrenamiento mensual y comparar contra no reentrenar. Revisar si Sandy dispara las alarmas. Salidas en `reports/monitoreo/` y pestaña «Monitoreo». Ficha 33. | `src/monitoreo.py`, `notebooks/15_monitoreo.ipynb`, `app/pestanas/monitoreo.py` | S5-T6 | L |
| S7-T4 | **Simulador «después del dataset»** (pestaña). Fecha simulada: hoy es 31/12/2012 a las 23:59; historial = últimos 14 días reales. Aviso visible: *«Estamos simulando que hoy es 31/12/2012 para tener datos en los cuales basarnos»*. Pronóstico de 1 día (01/01/2013) o 7 días. Ingreso simple por día (condición, temperatura mínima y máxima, humedad, viento) que `src/clima.py` convierte en 24 horas con la curva diurna típica del dataset; modo avanzado con tabla de 24 filas; plantillas. Calendario automático con feriados de EE. UU. (01/01 Año Nuevo, 21/01 Martin Luther King) y opción de marcar feriado. Usa el **modelo de producción**. La semana se encadena y muestra una banda de incertidumbre con el error por día de horizonte de S6-T7. Advertir que los últimos 14 días son fiestas de fin de año (demanda baja). Comparar con el mismo día de 2012. | `app/pestanas/simulador.py`, `src/clima.py` | S5-T6, S6-T7 | M |
| S7-T5 | **(Extra) Asistente RAG.** Corpus: informe, fichas y README, troceados por ficha y por sección. Embeddings de texto multilingües. Respuesta con la ficha o sección citada. Evaluar con las preguntas de defensa del equipo. Pestaña «Asistente». El LLM se elige antes de empezar (decisión pendiente §8). | `src/rag/`, `app/pestanas/asistente.py` | S5-T7 | M |

**Detalles de la pestaña «¿Y si el clima cambia?»** (ya creada en S5-T7; revisar aquí): sliders limitados al rango de entrenamiento (temperatura 0.8-41 °C, sensación 0-50 °C, viento 0-57 km/h, humedad 0-100 %), aviso fuera de rango, curva original frente a modificada y delta total y por hora. Mencionar en la defensa que el efecto de cada variable coincide con el SHAP de la Parte I.

**Hecho cuando:** el respaldo de análogos está evaluado e integrado; las pestañas de parecidos, monitoreo y simulador funcionan en el Space; la política está simulada y documentada con sus alarmas.

### Sprint 8: Integración, evaluación final y defensa

**Objetivo:** congelar, evaluar una vez, publicar y defender.

| ID | Tarea | Archivos | Depende de | Tamaño |
| :--- | :--- | :--- | :--- | :---: |
| S8-T1 | **Congelar el candidato** con la validación (tabla comparativa y bootstrap de los OOF). Ficha 34 con la decisión y sus razones. Después de esta ficha no se cambia el candidato. | `reports/decisiones.md` | S6-T5, S7-T1 | S |
| S8-T2 | **Evaluación final en test, una sola vez** (notebook 16): candidato frente a LightGBM de la Parte I (0.3505), con las mismas métricas y análisis de errores de la Parte I. Registrar en `parte2-test-final`. Ficha 35. | `notebooks/16_evaluacion_final_parte2.ipynb` | S8-T1 | S |
| S8-T3 | **Publicar modelos.** Reentrenar el candidato en todo el dataset (producción), alias en MLflow y subida al model repo con *model card*. | `models/`, Hugging Face | S8-T1 | S |
| S8-T4 | **Space final.** Todas las pestañas con el candidato; prueba manual con la lista de verificación de la demo (§6); tiempos de carga aceptables en el hardware gratuito. | `app/` | S8-T3 | M |
| S8-T5 | **Reproducibilidad.** Clonado limpio, entorno nuevo, `pytest`, notebooks 10 a 16 y una cifra del informe reproducida desde su `run_id`. | `README.md` | S8-T2 | S |
| S8-T6 | **Documentación y defensa.** Informe de la Parte II (por punto de la rúbrica), README actualizado, preguntas de defensa de la Parte II, guion de demo de 5 minutos (§6). | `reports/`, `docs/`, `informe/` | S8-T2, S8-T4 | L |

**Hecho cuando:** el Space y el model repo son públicos; el informe y el README enlazan ambos; el test se evaluó una vez; el repo se reproduce desde cero.

---

## 5. Pestañas de la demo (Gradio)

| # | Pestaña | Modelo | Qué hace el usuario | Tarea |
| :---: | :--- | :--- | :--- | :---: |
| 1 | Reproducir un día real | Evaluación | Elige un día del test (o un ejemplo: normal, lluvia, feriado, Sandy) y ve las 24 h predichas frente a lo real, con RMSLE y total del día. | S5-T7, S6-T7 |
| 2 | ¿Y si el clima cambia? | Evaluación | Parte de un día real y cambia el clima con plantillas o sliders; ve la curva nueva frente a la original y el delta. | S5-T7 |
| 3 | Próxima semana | Evaluación | Elige un lunes del test y ve 7 días encadenados frente a lo real y cómo crece el error. | S6-T7 |
| 4 | Simulador: después del dataset | **Producción** | Ingresa el clima de mañana o de la semana (01/01/2013 en adelante); ve la demanda con el aviso de fecha simulada. | S7-T4 |
| 5 | Días parecidos | — / Evaluación | Filtra, ve rankings y compara un día con sus parecidos (en demanda o en condiciones). | S7-T2 |
| 6 | Monitoreo | Evaluación | Ve la simulación diaria del test: métricas, alarmas, Sandy y reentrenamientos. | S7-T3 |
| 7 | Asistente (extra) | — | Pregunta sobre el proyecto y recibe una respuesta con la ficha citada. | S7-T5 |

Reglas de la app: no entrena ni simula en vivo; toda entrada pasa por la validación de `predict.py`; los avisos de limitaciones (escala de 2012, demanda total de la ciudad y no por estación, extrapolación de clima) se muestran en la propia pestaña.

---

## 6. Guion de demo para la defensa (5 minutos)

1. Pestaña 1 con Sandy: el modelo falla y se explica por qué.
2. Pestaña 2: poner lluvia por la tarde a un día soleado y ver caer la curva.
3. Pestaña 4: ingresar el clima de una semana de enero de 2013 y leer el aviso de fecha simulada.
4. Pestaña 5: el día de más demanda de 2012 y sus parecidos; diferencia de clima y de % de casuales.
5. Pestaña 6: la alarma que se habría disparado y el efecto del reentrenamiento.
6. Pestaña 7 (si existe): una pregunta del docente respondida con su ficha.

---

## 7. Fichas previstas

| Ficha | Tema | Tarea |
| :---: | :--- | :---: |
| 25 | Ensamble de semillas de LightGBM y ensamble con XGBoost | S5-T5 |
| 26 | Retuning de LightGBM con lags (Optuna) | S5-T5 |
| 27 | GRU | S6-T2 |
| 28 | TCN | S6-T3 |
| 29 | Chronos-2 sin reentrenar | S6-T4 |
| 30 | Ensamble final de validación | S6-T5 |
| 31 | Embeddings y clustering | S6-T6 |
| 32 | Días análogos como respaldo | S7-T1 |
| 33 | Monitoreo y política de actualización | S7-T3 |
| 34 | Candidato congelado | S8-T1 |
| 35 | Evaluación final de la Parte II en test | S8-T2 |

Una ficha no prevista se agrega con el siguiente número libre; no se renumeran las existentes.

---

## 8. Riesgos y decisiones pendientes del grupo

| Riesgo o decisión | Plan |
| :--- | :--- |
| Una librería no instala en Python 3.13 | Se detecta en S5-T1. Plan B documentado en ficha (por ejemplo Chronos-Bolt en lugar de Chronos-2, o dejar Chronos fuera). |
| La red no supera a LightGBM | Se reporta; puede entrar al ensamble si aporta. El punto de la rúbrica se cumple con un DL bien evaluado, no con ganar. |
| El Space es lento en el hardware gratuito | Precalcular todo; cargar los modelos una vez; Chronos-2 solo con resultados precalculados en la app. |
| Optimismo por reutilizar los mismos folds | Se dice en cada ficha y en el informe; la evaluación final en test es la cifra honesta. |
| **Pendiente:** LLM del asistente (API con clave como secreto del Space, o modelo abierto pequeño) | Decidir antes de S7-T5. |
| **Pendiente:** cuenta u organización dueña del Space y del model repo; licencia del dataset para subir `hour.csv` | Decidir antes de S5-T7. |
| **Pendiente:** si los datos recientes de Capital Bikeshare entran al alcance | Decidir con el resultado de S5-T8. |
| **Pendiente:** fechas de los sprints | Completar arriba. |

**Camino crítico** (lo que bloquea a los demás): S5-T1 → S5-T2 → S5-T3 → S5-T6 → S5-T7 → S6-T1. Conviene hacerlo primero. En paralelo se pueden tomar S5-T4, S5-T5 y S5-T8, y luego S6-T4 (Chronos) y S7-T3 (monitoreo), que solo dependen de la base.

---

## 9. Estado de las tareas

Actualizar esta tabla al tomar y al terminar cada tarea (estado: pendiente, en curso, hecho).

| ID | Estado | Quién | Rama o PR | Nota |
| :--- | :---: | :--- | :--- | :--- |
| S5-T1 | hecho | agente | `parte2/S5-T1-entorno` | 9 librerías instaladas y verificadas; `requirements-space.txt` creado; validación Parte I intacta (0.3732) |
| S5-T2 | hecho | agente | `parte2/S5-T2-tracking` | `src/tracking.py` y referencia `lgbm_final_parte1` (0.3732 ± 0.0566), run_id `8337348ebdc8416a8ad6ba24d5258ab0` |
| S5-T3 | hecho | agente | `parte2/S5-T3-oof` | Contrato OOF en `src/evaluate.py`; `reports/oof/lgbm.csv` (7 300 filas, 0.3732 ± 0.0566) adjunto a la referencia en MLflow |
| S5-T4 | hecho | agente | `parte2/S5-T4-pruebas` | 79 pruebas (1 lenta que reproduce 0.3505), `scripts/entrenar_evaluacion.py` y CI en `.github/workflows/pruebas.yml` |
| S5-T5 | hecho | agente | `parte2/S5-T5-mejoras` | Fichas 25 y 26. Los 4 candidatos cumplen la regla; propuesta de LightGBM v2: `lgbm_semillas` (0.3684, ningún fold peor). Decide S8-T1 |
| S5-T6 | hecho | agente | `parte2/S5-T6-servicio` | `src/servicio.py` (predictor `lgbm`); producción `models/prod/lgbm.joblib`, run_id `86030eea91d84cc68e1466e39661077f` |
| S5-T7 | hecho | agente | `parte2/S5-T7-app` | Esqueleto de la app y model repo publicado. El Space no se crea (Hugging Face exige PRO); el profesor autorizó otro hosting: despliegue en Render en S8-T4 |
| S5-T8 | hecho | agente | `parte2/S5-T8-datos-recientes` | Factible, pero demanda 2026 = 3.4 veces la de 2012 (RMSLE ~1.0). Decisión del PO: no entra como predicción; se cita como evidencia de deriva |
| S6-T1 | hecho | agente | `parte2/S6-T1-datos-dl` | `src/dl/datos.py` y 8 pruebas; baseline de sanidad 0.598 |
| S6-T2 | hecho | agente | `parte2/S6-T2-gru` | Ficha 27. GRU no supera a LightGBM (con yr 0.4190; sin yr 0.4563). Referencia para S6-T5/T6: `gru_con_yr`. El historial aporta en los 5 folds |
| S6-T3 | hecho | agente | `parte2/S6-T3-tcn` | Ficha 28. TCN 0.4031, no se adopta sola; lgbm_semillas + chronos2 + tcn 0.3482 en OOF, candidato para S6-T5 |
| S6-T4 | hecho | agente | `parte2/S6-T4-chronos` | Ficha 29. Chronos-2 0.4568 (peor en 5 folds); ensamble diagnóstico con lgbm 0.3573: candidato a S6-T5 |
| S6-T5 | hecho | agente | `parte2/S6-T5-ensamble` | Ficha 30. Candidato C = lgbm_semillas + chronos2 + tcn (pesos iguales, log): 0.3482, 1 fold peor. Pesos anidados sin ventaja |
| S6-T6 | hecho | agente | `parte2/S6-T6-embeddings` | Ficha 31. Proxy de análogos: calendario 0.3277, autoencoder 0.3402 (empate), GRU peor. S7-T1 usa autoencoder y compara con calendario |
| S6-T7 | hecho | agente | `parte2/S6-T7-proxima-semana`, `parte2/S6-T7b-integracion` | Error por horizonte (validación), pestaña «Próxima semana», predictores lgbm_semillas/tcn/gru/chronos2/ensamble en servicio, respaldo lgbm_sin_lags y superposición en «Reproducir». El ensamble no sirve para 2013 (Chronos-2 lee contexto del dataset) |
| S7-T1 | hecho | agente | `parte2/S7-T1-analogos` | Ficha 32. Análogos (calendario 0.5065) no superan a LightGBM sin lags (0.4562): respaldo = LightGBM sin lags; análogos como explicación (`reports/app/analogos.csv`) |
| S7-T2 | hecho | agente | `parte2/S7-T2-explorador`, `parte2/S7-T2b-condiciones` | Modos «demanda» y «condiciones» (análogos de la ficha 32) |
| S7-T3 | hecho | agente | `parte2/S7-T3-monitoreo` | Ficha 33. Alarma de error RMSLE > 0.475 durante 3 días; PSI solo informativo (> 0.60). Reentrenar cada mes: −1.0 %. Sandy no dispara la alarma |
| S7-T4 | hecho | agente | `parte2/S7-T4-simulador` | Simulador con `src/clima.py`, feriados 2013, banda por horizonte desde cualquier día (`error_horizonte_todos.csv`). Pendiente S8: banda asimétrica (sesgo −11 %) |
| S7-T5 | hecho | agente | `parte2/S7-T5-asistente`, `parte2/S7-T5-bedrock` | Asistente RAG: BM25 local (acierto@5 82 %) + Claude Haiku 5.5 vía Anthropic o Amazon Bedrock; sin credenciales, solo búsqueda |
| S8-T1 | hecho | PO | `parte2/S8-T1-congelar` | Ficha 34. Evaluación: C = lgbm_semillas + chronos2 + tcn (0.3482). Producción: LightGBM |
| S8-T2 | hecho | agente | `parte2/S8-T2-test-final` | Ficha 35. Test una sola vez: C 0.3103 vs Parte I 0.3505 (IC95 de la diferencia [−0.050, −0.030]); lgbm_semillas 0.3468 |
| S8-T3 | hecho | agente/usuario | `parte2/S8-T4-render` | Producción LightGBM (ficha 34); modelos publicados en el model repo de Hugging Face |
| S8-T4 | hecho | agente/usuario | `parte2/S8-T4-render` | Render (Blueprint `render.yaml`), requisitos sin torch, banda asimétrica. URL: https://bike-sharing-demanda.onrender.com/ .Verificada en vivo |
| S8-T5 | hecho | agente | `parte2/S8-T5-reproducibilidad` | Clon limpio: 260 pruebas, cifras de test y figura 16 reproducidas sin diferencias |
| S8-T6 | hecho | agente | `parte2/S8-T6-informe` | Informe Parte II, 35 preguntas de defensa, guion de demo, README |
