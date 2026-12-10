# Fichas de decisión

Registro de todo lo que se prueba fuera de lo visto en clase (labs 1, 4, 5, 6 y 7), según `plan_sprints.md` §2.1.
Reglas: se compara contra la versión de referencia con **el mismo split temporal y la misma métrica** (RMSLE de validación); se registra aunque no mejore; si no mejora de forma consistente entre folds, no se adopta.

## Plantilla

```text
Tema:            (p. ej. objetivo Poisson en LightGBM)
Responsable:
Por qué se probó:
Qué se hizo:     (configuración exacta, semilla, split)
Resultado:       (tabla: referencia vs. variante, RMSLE por fold)
Decisión:        adoptar / descartar / pendiente
Fuente consultada:
```

## Convenciones de las fichas de Joan (Sprint 2)
- Todo en `notebooks/03_modelado_supervisado.ipynb` (Parte II), validación con `get_cv()` (5 folds, `test_size=1460`, ventana expansiva) y solo train. LightGBM con `random_state=42`, `deterministic=True`.
- **Regla de adopción** (propuesta de Joan, en `CONFIG["regla_adopcion"]`, ajustable por el grupo): mejora del RMSLE medio ≥ 0.002 **y** peor en ≤ 1 de los 5 folds (un empate no cuenta como peor).
- Los folds 1 a 3 solo tienen 2011 en train: no pueden evaluar `yr` (ver ficha 1).

---

## Ficha 1 — Variante de tendencia (`yr` / `sin_yr` / `trend`)
```text
Tema:            Variable de tendencia en LightGBM
Responsable:     Joan
Por qué se probó: §4.2 punto 6 y §12.2: el crecimiento interanual puede no extrapolarse (los árboles no extrapolan).
Qué se hizo:     LightGBM base (n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20), objetivo log1p+MSE,
                 build_preprocessor(tendencia=...) y el resto provisional. Split: get_cv(), solo train.
Resultado:       RMSLE por fold (f1..f5) y media ± std
                 yr (referencia)  0.3951 0.4468 0.7938 0.4103 0.2755 | 0.4643 ± 0.1951
                 sin_yr           0.3951 0.4468 0.7938 0.6482 0.4009 | 0.5370 ± 0.1769  (peor en 2 folds; sin efecto en f1-f3)
                 trend            0.4577 0.4838 0.5344 0.4684 0.2753 | 0.4439 ± 0.0987  (mejor media, peor en 3 folds)
Decisión:        DESCARTAR sin_yr y trend; mantener yr. sin_yr empeora claramente cuando el train ya incluye 2012.
                 trend baja la media por el fold 3 pero empeora los folds 1, 2 y 4: no es consistente.
                 Hipótesis: la ganancia de trend en f3 es extrapolación de la tendencia intra-2011; a revisar si el test muestra sesgo.
Fuente consultada: plan §4.2 y §12.2. Sin fuente externa.
```

## Ficha 2 — Tratamiento de `windspeed = 0`
```text
Tema:            windspeed = 0: dejar / indicador / mediana
Responsable:     Joan
Por qué se probó: §4.3; el EDA mostró un salto 0 -> 0.0896 y frecuencia dependiente de hora y mes.
Qué se hizo:     Misma base que la ficha 1; build_preprocessor(windspeed_cero=...).
Resultado:       dejar (ref)  0.3951 0.4468 0.7938 0.4103 0.2755 | 0.4643 ± 0.1951
                 indicador    0.3951 0.4468 0.7938 0.4103 0.2755 | 0.4643 ± 0.1951  (idéntico: un árbol ya separa windspeed <= 0)
                 mediana      0.3922 0.4513 0.7940 0.4086 0.2778 | 0.4648 ± 0.1949  (mejor en 2 folds, peor en 3)
Decisión:        DESCARTAR indicador y mediana; mantener dejar. Sin efecto medible en LightGBM.
                 Hipótesis: no dice nada sobre modelos lineales (Pardo).
Fuente consultada: ninguna externa.
```

## Ficha 3 — Tratamiento de `hum = 0`
```text
Tema:            hum = 0: mediana (provisional) vs dejar
Responsable:     Joan
Por qué se probó: §4.3; 22 filas, todas el 2011-03-10.
Qué se hizo:     Misma base; build_preprocessor(hum_cero=...).
Resultado:       mediana (ref)  0.3951 0.4468 0.7938 0.4103 0.2755 | 0.4643 ± 0.1951
                 dejar          0.3892 0.4464 0.7849 0.4155 0.2760 | 0.4624 ± 0.1914  (mejora 0.0019 < 0.002; peor en 2 folds)
Decisión:        DESCARTAR el cambio; mantener mediana. Efecto mínimo y no consistente.
Fuente consultada: ninguna externa.
```

## Ficha 4 — Tuning de LightGBM (`RandomizedSearchCV` + `TimeSeriesSplit`)
```text
Tema:            Hiperparámetros de LightGBM
Responsable:     Joan
Por qué se probó: §6.4: rangos iniciales del plan, "repetir con varias semillas y reportar la variación entre folds".
Qué se hizo:     RandomizedSearchCV con TransformedTargetRegressor(log1p/expm1), scoring = RMSLE de src.evaluate, cv=get_cv(),
                 n_iter=40, random_state=42, n_jobs=1. Rangos: num_leaves [31,127], min_child_samples [20,100],
                 learning_rate [0.03,0.08], n_estimators [300,1200], colsample_bytree [0.7,0.9], reg_lambda [0.1,10] (log).
                 Sin early stopping (n_estimators fijo como hiperparámetro). Tiempo de búsqueda: ~300-350 s.
Resultado:       Referencia 0.4643 ± 0.1951. Mejor: n_estimators=524, learning_rate=0.0462, num_leaves=31, min_child_samples=81,
                 colsample_bytree=0.8767, reg_lambda=0.2857 -> f1..f5 = 0.3709 0.4394 0.7797 0.4090 0.2754 | 0.4549 ± 0.1918
                 (mejor en 5 folds). 3 semillas (42, 7, 123): 0.4549, 0.4552, 0.4551; desviación entre semillas 0.0002.
                 Los 8 mejores candidatos están entre 0.4549 y 0.4587 (superficie plana).
Decisión:        ADOPTAR (cumple la regla). Puntaje optimista (mejor de 40 sobre los mismos folds). Valores en CONFIG["lgbm"]["params_tuneados"].
Fuente consultada: plan §6.4 (rangos). Sin fuente externa.
```

## Ficha 5 — Objetivo Poisson vs `log1p` + MSE
```text
Tema:            objective='poisson' sobre cnt vs log1p(cnt) con MSE
Responsable:     Joan
Por qué se probó: §6.3 y §12.2 punto 4; Poisson es natural para conteos y se compara en RMSLE y MAE.
Qué se hizo:     Hiperparámetros del tuning (ficha 4) en ambos; Poisson entrenado sobre cnt, log_target=False. Mismos folds.
Resultado:       RMSLE f1..f5 | media ± std | MAE medio
                 log1p+MSE  0.3709 0.4394 0.7797 0.4090 0.2754 | 0.4549 ± 0.1918 | 47.21
                 Poisson    0.3682 0.4659 0.7094 0.4063 0.2870 | 0.4473 ± 0.1602 | 46.69
                 Mejor en 3 folds, peor en 2; en f4-f5 efecto medio -0.0044. La ganancia viene del fold 3.
Decisión:        DESCARTAR (no cumple la regla: peor en 2 folds). Los hiperparámetros se tunearon para log1p, lo que puede
                 favorecerlo. Hipótesis: merecería una prueba con tuning propio si el grupo quiere insistir.
Fuente consultada: plan §6.3. Sin fuente externa.
```

## Ficha 6 — Factor de *smearing* de Duan al revertir el log
```text
Tema:            Corrección de sesgo de expm1(log1p(y)): ŷ = exp(p)·φ − 1, φ = media(exp(residuo))
Responsable:     Joan
Por qué se probó: §6.3 y §12.1: medir el sesgo antes de corregir.
Qué se hizo:     Mejor configuración del tuning, objetivo log1p; φ calculado con residuos de train de cada fold (en muestra).
Resultado:       φ por fold: 1.0240 1.0261 1.0290 1.0305 1.0309 (media 1.028).
                 Sesgo medio (ŷ − y): -30.5 sin φ; -26.0 con φ.  RMSLE 0.4549 -> 0.4466; MAE 47.21 -> 45.93; RMSE 70.60 -> 69.11.
                 RMSLE empeora en f2 (0.4394 -> 0.4458) y f5 (0.2754 -> 0.2755).
Decisión:        NO ADOPTAR (peor en 2 folds). El sesgo mezcla la reversión del log con la subestimación por tendencia (f3, f4).
                 Pendiente: φ en muestra es optimista; reevaluar en el Sprint 4 solo si interesa MAE o RMSE.
Fuente consultada: plan §6.3 y §12.1. Duan (1983), "The smearing estimate", JASA: citado por el plan, no consultado directamente (pendiente).
```

## Ficha 7 — Lags de 24 h y 168 h (extra §6.4)
```text
Tema:            lag_24 y lag_168 de cnt
Responsable:     Joan
Por qué se probó: §6.4 extra 3 y §2.2: con el horizonte "día siguiente" ambos están disponibles al predecir el día D.
Qué se hizo:     agregar_lags(df) sobre la serie completa reindexada (solo mira el pasado); build_preprocessor(lags=...);
                 LightGBM con los parámetros de la ficha 4; get_cv(gap=24) (§4.1) y la referencia recalculada con ese mismo gap.
Resultado:       RMSLE f1..f5 | media ± std | folds mejor/peor
                 sin lags (ref) 0.3821 0.4395 0.7786 0.4061 0.2747 | 0.4562 ± 0.1905 |
                 lag_24         0.3818 0.4106 0.6339 0.3837 0.2734 | 0.4167 ± 0.1323 | 5/0
                 lag_168        0.3796 0.4554 0.5969 0.3565 0.2833 | 0.4143 ± 0.1191 | 3/2
                 lag_24+lag_168 0.3751 0.4374 0.5044 0.3572 0.2782 | 0.3905 ± 0.0853 | 4/1
Decisión:        ADOPTAR lag_24 + lag_168 (cumple la regla). Válido solo con el horizonte "día siguiente"; depende de que el día
                 anterior esté completo (lags NaN: 132 y 265 filas en train). Pendiente: decisión del grupo: si los demás modelos
                 también los usan, para que la tabla comparativa sea justa.
Fuente consultada: plan §2.2, §4.1, §6.4. Sin fuente externa.
```

## Convenciones de las fichas de Pardo (Sprint 2)
- Ridge/Lasso en `notebooks/03b_ridge.ipynb`, con `get_cv()` y `validar_temporal` (solo train), objetivo `log1p`, misma regla de adopción.
- Clustering en `notebooks/02_no_supervisado.ipynb`, ajustado solo con train, `random_state=42`.

## Ficha 8 — Codificación de la hora en Ridge (splines periódicos vs One-Hot vs sin/cos)
```text
Tema:            Codificación de la hora para modelos lineales
Responsable:     Pardo
Por qué se probó: plan_sprints.md §5; un lineal no puede representar dos picos con la hora entera.
Qué se hizo:     PrepLineal (src/lineales.py) sobre build_preprocessor(escalar=True) sin modificarlo; Ridge(alpha=1).
                 Splines: SplineTransformer(degree=3, 13 nudos en [0,24], extrapolation='periodic'). Con y sin hr_workingday.
Resultado:       Sin hr_workingday: entero 1.0992 | sin_cos 0.9475 | One-Hot 0.6786 | splines 0.6800.
                 Con hr_workingday (contrato): las cuatro entre 0.4930 y 0.4932 (sin/cos, One-Hot y splines peor en 2/5 folds).
                 Splines × workingday sin hr_workingday: k=7 0.5791, k=9 0.5404, k=13 0.4966, k=25 0.4932.
Decisión:        DESCARTAR el cambio; mantener hora='entero'. La interacción hora × workingday del contrato ya captura el perfil.
Fuente consultada: scikit-learn, "Time-related feature engineering" (galería de ejemplos); docs de SplineTransformer.
```

## Ficha 9 — Interacción hora × temperatura en Ridge
```text
Tema:            Splines de la hora multiplicados por temp_c (escalada)
Responsable:     Pardo
Por qué se probó: el efecto de la temperatura depende de la hora; un lineal no lo aprende sin interacción.
Qué se hizo:     PrepLineal(codif_hora='splines', interaccion_temp=True) + hr_workingday; Ridge(alpha=1). 90 columnas.
Resultado:       contrato (ref)  0.3831 0.5318 0.7578 0.4264 0.3661 | 0.4930 ± 0.1614
                 splines × temp  0.3821 0.5243 0.7489 0.4235 0.3638 | 0.4885 ± 0.1583  (mejor en 5/5 folds)
                 One-Hot × temp  0.4885 (igual, 24 columnas más).
                 Ridge alpha 0.1-3: 0.4885-0.4886; Lasso alpha=1e-4: 0.4884 (peor en 1 fold, mejora 0.0001 < 0.002).
Decisión:        ADOPTAR para Ridge (cumple la regla). Ridge(alpha=1). Lasso no se adopta.
Fuente consultada: scikit-learn, "Time-related feature engineering" (sección de interacciones).
```

## Ficha 10 — Lags de 24 h y 168 h en Ridge
```text
Tema:            lag_24 y lag_168 en el Ridge final
Responsable:     Pardo
Por qué se probó: decisión 8a del grupo (¿lags para todos?); mismo protocolo que la ficha 7.
Qué se hizo:     agregar_lags sobre la serie completa; NaN de los lags imputados con la mediana de train del fold
                 (dentro de PrepLineal); get_cv(gap=24); referencia recalculada con gap=24.
Resultado:       sin lags (ref)  0.3818 0.5243 0.7487 0.4246 0.3650 | 0.4889 ± 0.1579
                 con lags        0.3810 0.5031 0.6958 0.4338 0.3693 | 0.4766 ± 0.1335  (mejor en 3, peor en 2)
Decisión:        NO ADOPTAR con la regla actual (peor en 2 folds). Si el grupo decide lags para todos, Ridge mejora en media.
Fuente consultada: plan §2.2, §4.1. Sin fuente externa.
```

## Ficha 11 — Estabilidad de clusters (bootstrap y temporal)
```text
Tema:            Elección de k con estabilidad cuando los índices internos no deciden
Responsable:     Pardo
Por qué se probó: silueta 0.17-0.20 para todo k y BIC del GMM sin mínimo: los índices no eligen k.
Qué se hizo:     K-Means (n_init=10) sobre las 6 entradas de §5.1 escaladas con train. ARI contra el modelo base con:
                 semillas 1/7/123, 10 remuestreos bootstrap, y ajuste solo con 2011 asignando todo el train.
Resultado:       k=2: semillas 0.990, bootstrap 0.968 (mín 0.937), 2011→todo 0.876
                 k=4: semillas 0.997, bootstrap 0.950 (mín 0.864), 2011→todo 0.955
                 k=6: semillas 0.981, bootstrap 0.936 (mín 0.874), 2011→todo 0.805
Decisión:        ADOPTAR k=4 (más estable en el tiempo e interpretable). Se reporta que la estructura es débil.
Fuente consultada: docs de scikit-learn (adjusted_rand_score, silhouette_score); labs 5 y 6.
```

## Convenciones de las fichas de José (Sprint 2)
- Random Forest en `notebooks/03c_random_forest.ipynb` y AutoML en `notebooks/04_automl_benchmark.ipynb`, con `get_cv()` y `validar_temporal` (solo train), objetivo `log1p`, misma regla de adopción.

## Ficha 12 — Tuning de Random Forest (`max_features`, `min_samples_leaf`, `max_depth`)
```text
Tema:            Hiperparámetros de Random Forest
Responsable:     José
Por qué se probó: plan_sprints.md §5; el RF por defecto es el punto de partida del modelo de bagging.
Qué se hizo:     ParameterSampler (10 candidatos, random_state=42) sobre max_features [0.3, 0.5, 0.7, 1.0], min_samples_leaf [1, 2, 5, 10, 20],
                 max_depth [None, 15, 25]; cada candidato con n_estimators=150 y validar_temporal (get_cv(), 5 folds). El mejor se midió con 300 árboles.
Resultado:       RF base (300 árboles, defaults)   f1..f5 = 0.3946 0.4878 0.7650 0.4825 0.3133 | 0.4887 ± 0.1703
                 RF tuneado (max_features=0.5, min_samples_leaf=1, max_depth=25)
                                                    f1..f5 = 0.3780 0.4544 0.7630 0.5114 0.3063 | 0.4827 ± 0.1748
                 Mejora media 0.0060; mejor en 4 folds y peor en 1 (fold 4). Hojas grandes (min_samples_leaf >= 10) empeoran (0.50-0.51).
Decisión:        ADOPTAR (cumple la regla). Puntaje optimista (mejor de 10 sobre los mismos folds). RF queda 13.6 % mejor que el baseline (0.5585)
                 y 0.0277 peor que LightGBM con tuning (0.4549); equivale a Ridge (0.4885).
Fuente consultada: documentación de scikit-learn (RandomForestRegressor). Sin fuente externa adicional.
```

## Ficha 13 — Lags de 24 h y 168 h en Random Forest
```text
Tema:            lag_24 y lag_168 de cnt en Random Forest (insumo para la decisión 8a del grupo)
Responsable:     José
Por qué se probó: ficha 7 de Joan (lags con LightGBM) y ficha 10 de Pardo (lags con Ridge); la tabla es justa solo si se reportan las dos vías.
Qué se hizo:     agregar_lags(df) sobre la serie completa; build_preprocessor(lags=...); RF con los parámetros de la ficha 12;
                 get_cv(gap=24) y referencia recalculada con ese mismo gap. Los NaN de los lags los admite RandomForestRegressor.
Resultado:       RMSLE f1..f5 | media ± std | folds mejor/peor
                 sin lags (ref, gap=24) 0.3800 0.4571 0.7638 0.5075 0.3055 | 0.4828 ± 0.1748 |
                 lag_24 + lag_168       0.4176 0.4690 0.4595 0.3964 0.3195 | 0.4124 ± 0.0599 | 2/3
Decisión:        DESCARTAR según la regla (peor en 3 folds), aunque la media mejora 0.0704. La ganancia está concentrada en los folds 3 y 4
                 (donde el train solo cubre 2011 y los árboles no extrapolan la tendencia; los lags aportan el nivel reciente) y empeora en los folds 1, 2 y 5.
                 Hipótesis: los lags actúan como corrector de tendencia más que como señal horaria fina.
Fuente consultada: sin fuente externa.
```

## Ficha 14 — AutoML con FLAML como benchmark
```text
Tema:            Herramienta AutoML y comparación con el mejor modelo manual
Responsable:     José
Por qué se probó: guía EC2 §3.6 (AutoML obligatorio) y plan §7. Se eligió FLAML porque corre en Python 3.13 sin Java (PyCaret 3.3 exige <= 3.11,
                 H2O exige Java) y acepta un objeto splitter en split_type: se le pasa exactamente get_cv().
Qué se hizo:     FLAML 2.7.0 en Python 3.13.14 / Windows 10, task=regression, metric=rmse sobre log1p(cnt) (equivale a RMSLE), eval_method=cv,
                 split_type=get_cv() (gap=0) o get_cv(gap=24) con lags, estimator_list=[lgbm, rf, extra_tree], time_budget=300 s, seed=42, n_jobs=-1.
                 El mejor estimador se re-evaluó con validar_temporal.
                 Desviación controlada: el preprocesador se ajustó una vez con todo train para la búsqueda (FLAML recibe una matriz); la re-evaluación sí lo ajusta por fold.
Resultado:       RMSLE f1..f5 | media ± std
                 Manual: LightGBM + tuning (gap=0)  0.3709 0.4394 0.7797 0.4090 0.2754 | 0.4549 ± 0.1918
                 AutoML sin lags (lgbm, gap=0)      0.3732 0.4366 0.7702 0.3599 0.2623 | 0.4405 ± 0.1946  (mejor en 4/5; diferencia 0.0144)
                 Manual: LightGBM + lags (gap=24)   0.3751 0.4374 0.5044 0.3572 0.2782 | 0.3905 ± 0.0853
                 AutoML con lags (lgbm, gap=24)     0.3943 0.4234 0.4736 0.3581 0.2885 | 0.3876 ± 0.0697  (mejor en 2/5; diferencia 0.0029)
                 Pérdida interna de FLAML vs validar_temporal: 0.4407 vs 0.4405 (sin lags), 0.3876 vs 0.3876 (con lags). 12 configuraciones por vía en 300 s.
                 Configuración ganadora sin lags: num_leaves=4, min_child_samples=18, learning_rate=0.080, n_estimators=2027, reg_alpha=2.8.
                 Configuración ganadora con lags: num_leaves=55, min_child_samples=37, learning_rate=0.060, n_estimators=185, colsample_bytree=0.42.
Decisión:        ADOPTAR FLAML como benchmark. Sin lags AutoML supera al mejor manual (0.4405 vs 0.4549); con lags prácticamente empatan (0.3876 vs 0.3905).
                 Hipótesis: sin lags AutoML eligió árboles muy pequeños (num_leaves=4); según la ficha 4, el tuning manual exploró num_leaves en [31, 127].
                 Con lags eligió árboles más grandes (num_leaves=55). Con la misma semilla y distinto hardware (hipótesis: explicación de José, no verificable con los archivos del repositorio) la configuración ganadora cambió, pero el RMSLE casi no:
                 la búsqueda no es reproducible al detalle y el resultado sí es estable. El puntaje de AutoML también es optimista (la búsqueda ve los mismos folds).
                 No cambia el modelo final por sí solo: la elección es del Sprint 3.
Fuente consultada: documentación y código de FLAML (decide_split_type acepta splitter con split y get_n_splits). Sin fuente externa adicional.
Corrección (Joan, Sprint 3): las cifras de esta ficha se actualizaron para que coincidan con la salida ejecutada de
                 notebooks/04_automl_benchmark.ipynb, reports/jose/automl_comparacion.csv y reports/jose/automl_config.json.
                 Antes decía: RMSLE 0.4408 ± 0.1879 (sin lags) y 0.3881 ± 0.0803 (con lags); learning_rate=0.594, n_estimators=177,
                 num_leaves=4, min_child_samples=54, reg_alpha=6.4; 14 y 13 configuraciones; pérdidas internas 0.4404/0.4408 y
                 0.3873/0.3881; diferencias 0.0140 y 0.0024; RMSLE por fold distintos. Esos valores parecen venir de una ejecución
                 anterior de FLAML (su resultado depende del tiempo de cómputo). La decisión de José (adoptar FLAML como benchmark) no cambia.
                 (José corrigió esta ficha de forma independiente en eb3c8a2 con las mismas cifras; al integrar las ramas se conservó su redacción de las líneas de configuración y decisión.)
```

## Convenciones de las fichas de Joan (Sprint 3)
- Todo en `notebooks/05_comparacion_y_errores.ipynb`, solo train y `get_cv()` (sin lags `gap=0`; con lags `gap=24`). Ningún modelo se reentrena con todo train: se ajustan dentro de cada fold y las predicciones analizadas son las de la ventana de validación (fuera de muestra). El test no se carga.

## Ficha 15 — Reconstrucción de AutoML a partir de su configuración ganadora
```text
Tema:            Reproducir el modelo ganador de FLAML sin repetir la búsqueda
Responsable:     Joan
Por qué se probó: la tabla comparativa y el análisis de residuos necesitan las predicciones por fold de AutoML, que el CSV de José no tiene;
                 la búsqueda de FLAML depende del tiempo de cómputo (las dos versiones de la ficha 14 lo muestran), así que repetirla no es reproducible.
Qué se hizo:     Se tomó mejor_config de reports/jose/automl_config.json y se construyó LGBMRegressor(max_bin=2**log_max_bin - 1, n_jobs=-1, ...)
                 dentro del mismo Pipeline (build_preprocessor + modelo). Validación con get_cv() (gap=0) y get_cv(gap=24) con lags.
                 Comprobación previa: con flaml.AutoML(starting_points, max_iter=1) el estimador resultante tiene los mismos parámetros.
Resultado:       RMSLE medio sin lags 0.4405 (JSON: 0.440451...), con lags 0.3876 (JSON: 0.387568...); coincide a 6 decimales y los 5 RMSLE por fold
                 coinciden con automl_comparacion.csv (tolerancia 6e-5). Es el mismo modelo que evaluó José.
Decisión:        ADOPTAR el método para el análisis del Sprint 3. No se modifica el notebook 04 ni los resultados de José.
Fuente consultada: código y documentación de FLAML (LGBMEstimator); automl_config.json. Se detectó que requirements.txt necesitaba flaml[automl].
```

## Ficha 16 — Comparación fold a fold y bootstrap por bloques de días entre los finalistas
```text
Tema:            ¿Se distinguen LightGBM manual y AutoML (FLAML)?
Responsable:     Joan
Por qué se probó: la diferencia entre modelos (~0.03) es menor que la desviación entre folds (0.06-0.19); §8.2 sugiere un bootstrap en bloques de días.
Qué se hizo:     Diferencia de RMSLE por fold (LightGBM - AutoML) y bootstrap de DÍAS completos sobre las 7 300 horas de validación
                 (2 000 réplicas, semilla 42; métrica = RMSLE agrupado, no media de folds).
Resultado:       Sin lags: diferencia por fold -0.0023 0.0028 0.0094 0.0491 0.0131 (AutoML mejor en 4/5); agrupada +0.0125, IC95% [0.0077, 0.0175].
                 Con lags: -0.0192 0.0140 0.0308 -0.0009 -0.0103 (AutoML mejor en 2/5); media +0.0029; agrupada +0.0053, IC95% [-0.0005, 0.0105];
                 LightGBM sale mejor en 3.5 % de las réplicas.
Decisión:        Sin lags AutoML es mejor de forma consistente; con lags es un empate práctico. Hipótesis: los IC solo miden la variación entre días dentro
                 de las mismas 5 ventanas (no su heterogeneidad): son optimistas.
Fuente consultada: plan §8.2 (bootstrap en bloques de días). Sin fuente externa.
```

## Ficha 17 — Errores por cluster y por corte (hora, día, feriado, clima, mes)
```text
Tema:            Dónde falla el modelo (residuos fuera de muestra)
Responsable:     Joan
Por qué se probó: §8.2, plan_sprints.md §6 (residuos, sesgo y errores por cluster).
Qué se hizo:     Residuo e = log1p(y) - log1p(pred) sobre las 7 300 horas de validación de cada modelo. Cortes: valor predicho, mes, hora, día de la semana,
                 holiday, weathersit >= 3, workingday y cluster. Clusters de Pardo regenerados con src/clustering.py (K-Means k=4, ajustados con todo train,
                 sin target): tamaños 3495/3133/3373/3002 = los del notebook 02.
Resultado:       Sesgo medio +0.110 (LightGBM + lags), +0.103 (AutoML + lags), +0.188 (sin lags): subestiman. Concentrado en ene-mar de 2012
                 (+0.405, +0.299, +0.161; sin lags +0.766 y +0.587 en ene-feb). Dispersión del residuo 0.496 (poca demanda) -> 0.189 (mucha): no es homocedástico.
                 RMSLE: clima adverso 0.602 vs 0.370; feriado 0.582 vs 0.390; hora 2:00 0.533, mediodía-tarde 0.326-0.343; no laborable 0.442 vs 0.375.
                 Por cluster (LightGBM + lags): 0.282 / 0.426 / 0.464 / 0.392; los lags bajan el error en los 4.
Decisión:        DOCUMENTAR (no hay un cambio de modelo). Los clusters son hipótesis (silueta 0.18) y se usan solo para describir el error.
                 Atención: mes y fold están confundidos; ningún mes de validación es julio ni agosto; las ventanas participaron en el ajuste del clustering (sin target).
Fuente consultada: plan §5 y §8.2; resumen de Pardo.
```

## Ficha 18 — Interpretabilidad: permutación por grupos y SHAP
```text
Tema:            Qué variables usa LightGBM con lags (y AutoML)
Responsable:     Joan
Por qué se probó: §8.3; SHAP y permutación no son parte de los labs 1, 4, 5, 6 y 7.
Qué se hizo:     Modelos ajustados dentro de los folds 3, 4 y 5 (vía con lags) y explicados sobre la ventana de validación de ese fold.
                 Permutación de columnas crudas por GRUPOS (temp+atemp, lags, tipo de día, ...) con 5 repeticiones, semilla 42, midiendo el aumento de RMSLE.
                 SHAP TreeExplainer (log1p), columnas agrupadas por origen; aditividad comprobada. Variable de control: dteday.
Resultado:       Hora (hr + hr x workingday) y lags dominan: SHAP hr ~23-25 %, lag_168 22-28 %, lag_24 ~8 %, hr x workingday 12-14 % del |SHAP| total.
                 Permutación: hr 0.65-0.81, lags 0.45-0.73. lag_168 pesa más que lag_24 en LightGBM; AutoML usa más lag_24. dteday = 0 (control).
Decisión:        DOCUMENTAR. Hipótesis: la permutación de yr da 0 porque yr es constante dentro de cada ventana de validación (limitación del método); SHAP sí lo detecta (~6 % en folds 4-5).
                 Salvedad: variables correlacionadas (temp/atemp, lag_24/lag_168) reparten importancia; no son efectos causales.
Fuente consultada: documentación de SHAP (TreeExplainer) y de scikit-learn (permutation importance, inspección de modelos). Sin fuente externa adicional.
```

## Ficha 19 — Propuesta de modelo final (pendiente de decisión de Joan)
```text
Tema:            Elección del modelo final entre LightGBM manual y AutoML (FLAML), con lags
Responsable:     Joan (propuesta del Sprint 3)
Por qué se probó: plan_sprints.md §6: elegir con argumentos, no solo por la métrica.
Qué se hizo:     Tabla de 12 criterios con cifras del notebook 05 (rendimiento, estabilidad, peor fold, folds ganados, IC por bootstrap, complejidad,
                 tiempo, interpretabilidad, reproducibilidad, dependencias). Se descartan baseline, Ridge y Random Forest por rendimiento.
Resultado:       Con lags: LightGBM manual 0.3905 ± 0.0853 (peor fold 0.5044; gana 3/5 folds; 524 x 31 hojas); AutoML 0.3876 ± 0.0697 (peor fold 0.4736; 185 x 55 hojas).
                 Sin lags: AutoML 0.4405 vs LightGBM 0.4549 (AutoML mejor en 4/5, IC95% [0.0077, 0.0175]).
Decisión:        PENDIENTE. Propuesta: LightGBM con lag_24 + lag_168 y la configuración encontrada por AutoML; el LightGBM manual queda como alternativa
                 igualmente válida (empate práctico). Si el grupo no usa lags: AutoML sin lags. El modelo final NO se reentrena con todo train hasta confirmar.
Fuente consultada: notebook 05, fichas 4, 7, 13, 14, 15 y 16.
```

## Ficha 20 — Horizonte de pronóstico y lags (día siguiente vs semana siguiente; `lag_336`)
```text
Tema:            Qué lags existen según el horizonte y cuánto rinde cada escenario
Responsable:     Joan
Por qué se probó: pregunta de negocio (¿día o semana?) previa a elegir el modelo final: lag_24 solo existe a <= 24 h; lag_168 sirve para toda la semana siguiente.
Qué se hizo:     notebooks/06_horizonte_y_lags.ipynb. Mismos hiperparámetros ya registrados (LightGBM de la ficha 4; AutoML de la ficha 14 con su config sin lags
                 y con lags, sin re-tuning), get_cv(gap=24), solo train. Escenarios: sin lags; solo lag_168; lag_168 + lag_336 (semana); solo lag_24;
                 lag_24 + lag_168 emitido a las 00:00 (día); idem emitido a las 18:00 (lag_24 = NaN en horas 18-23, entrenado así); y entrenado con lags
                 completos pero usado sin lag_24 (caso de falla). lag_336 = misma hora de hace dos semanas (nuevo).
Resultado:       RMSLE medio (LightGBM manual | AutoML config sin lags | AutoML config con lags):
                 sin lags 0.4562 | 0.4417 | 0.4491;  lag_168 0.4143 | 0.4075 | 0.4154;  lag_168+lag_336 0.3893 | 0.3863 | 0.3918;
                 lag_24 0.4167 | 0.4091 | 0.4126;  día 00:00 0.3905 | 0.3855 | 0.3876;  día 18:00 0.4015 | 0.3975 | 0.4014;
                 falla (sin lag_24) 0.4131 | 0.4173 | 0.4460.
                 Regla del equipo vs sin lags: la cumplen solo lag_24 (LightGBM y AutoML con lags) y lag_24+lag_168 (LightGBM); los esquemas semanales mejoran la media
                 (LightGBM 0.0669, 14.7 %) pero empeoran 3 folds (entre 0.009 y 0.014) y no la cumplen.
Decisión:        PENDIENTE (decide Joan/grupo). Evidencia: día (00:00) y semana (lag_168 + lag_336) empatan en precisión, así que los lags no obligan a un horizonte diario.
                 Falta medir el efecto de un pronóstico de clima a una semana (§8.4). La config de AutoML con lags es la más frágil si falta lag_24 (0.4460).
                 Atención: 6 escenarios x 3 configuraciones sobre los mismos folds: el mejor escenario está algo sobreestimado. Pendiente: lag_24 + lag_168 + lag_336 no se probó.
Fuente consultada: plan §2.2, §4.1, §6.4, §8.4. Sin fuente externa.
```

## Ficha 21 — Tres lags (24, 168 y 336) y selección de horizonte y modelo
```text
Tema:            lag_24 + lag_168 + lag_336 y elección final entre día/semana y entre LightGBM manual/AutoML
Responsable:     Joan
Por qué se probó: ficha 20 dejó pendiente la combinación de los tres lags; la decisión de horizonte y modelo final depende de ella.
Qué se hizo:     notebooks/06_horizonte_y_lags.ipynb, secciones 2 a 5. Mismos hiperparámetros (ficha 4; ficha 14 con sus dos configuraciones), get_cv(gap=24), solo train.
                 Escenarios con los tres lags: emitido a las 00:00, emitido a las 18:00 (lag_24 = NaN en horas 18-23) y entrenado con los tres lags pero usado sin lag_24.
                 Bootstrap por días (2 000 réplicas, semilla 42) sobre las predicciones fuera de muestra de tres candidatos.
Resultado:       RMSLE medio (LightGBM manual | AutoML config sin lags | AutoML config con lags):
                 3 lags, 00:00: 0.3732 ± 0.0566 | 0.3738 ± 0.0673 | 0.3766 ± 0.0604;  3 lags, 18:00: 0.3823 | 0.3826 | 0.3838;
                 falla de lag_24 (entrenado con 3 lags): 0.3862 | 0.3985 | 0.4077.
                 LightGBM manual, 3 lags, por fold: 0.3902 0.4311 0.4117 0.3412 0.2916 (frente a sin lags 0.3821 0.4395 0.7786 0.4061 0.2747: peor en f1 y f5).
                 Bootstrap: A (LightGBM, 3 lags, día) - B (AutoML, 3 lags, día) = -0.0020, IC95% [-0.0081, 0.0039];
                 A - C (LightGBM, lag_168 + lag_336, semana) = -0.0188, IC95% [-0.0243, -0.0133]. Día mejor que semana en 3 de 5 folds (media 0.0161).
Decisión:        PROPUESTA (decide Joan): horizonte día siguiente (emitido a las 00:00) y LightGBM manual con lag_24, lag_168 y lag_336.
                 Formalmente NO cumple la regla de adopción (peor en 2 folds: f1 +0.008, f5 +0.017) aunque mejora la media en 0.0831 (18.2 %); la ganancia viene del fold 3.
                 Si se exige la regla estricta: LightGBM con lag_24 + lag_168 (0.3905). Alternativa semanal: lag_168 + lag_336 (0.3893).
                 Atención: clima observado (no pronosticado); hiperparámetros tuneados sin lags; varios escenarios sobre los mismos folds (optimismo).
Fuente consultada: plan §2.2, §4.1, §6.4, §8.2 y §8.4. Sin fuente externa.
```

## Convenciones de las fichas de Joan (Sprint 4)
- El modelo final se fijó en el Sprint 3 (fichas 20 y 21) **antes de ver el test**. Se reentrena una vez con todo train y se evalúa una vez (notebook 07); la validación operativa (notebook 08) usa esas mismas predicciones, sin reajustar nada.

## Ficha 22 — Evaluación final en test y política de no cambiar el modelo después de verlo
```text
Tema:            Evaluación única en el hold-out jul-dic 2012
Responsable:     Joan
Por qué se probó: §4.1 y §8.1: una sola evaluación del modelo final; tabla comparativa de referencia.
Qué se hizo:     notebooks/07_evaluacion_final_test.ipynb. LightGBM (params de la ficha 4) + lag_24, lag_168, lag_336, objetivo log1p, reentrenado con las 13 003 horas
                 de train y evaluado sobre las 4 376 horas con registro del test. Predicciones guardadas (reports/joan/test_predicciones.csv). Los otros modelos
                 (baseline, Ridge, Random Forest, LightGBM sin lags, AutoML) se evaluaron como referencia; no se usaron para decidir.
Resultado:       FINAL en test: RMSLE 0.3505 | RMSE 69.99 | MAE 43.11 | R2 0.8985 (validación 0.3732 ± 0.0566). Baseline 0.5999 (el final lo mejora 41.6 %).
                 Referencias: LightGBM sin lags 0.3463, Ridge 0.3857/0.3802, Random Forest 0.3812/0.3795, AutoML (config sin lags) 0.3271/0.3389 (sin lags / con 3 lags).
                 Los lags NO mejoraron a LightGBM en el test: peor en jul-oct (0.269 -> 0.333 en julio), mejor en nov-dic (0.492 -> 0.466 en diciembre).
                 RMSLE mensual del final: 0.333 0.243 0.290 0.308 0.412 0.466 (jul-dic). Peores cortes: clima adverso 0.654 (sesgo +0.182), feriados 0.664 (sobreestima),
                 madrugada (2:00 = 0.520). Sandy: el 30-oct (solo 11 horas registradas) predice 1.46 veces lo real en esas horas.
Decisión:        MANTENER el modelo elegido en el Sprint 3. AutoML sin lags fue el mejor en el test (0.3271, 6.7 % mejor), pero cambiar de modelo con el test
                 dejaría la cifra sin estimación independiente; si el grupo lo decide, debe documentarse que la elección usó el test.
                 Hipótesis: los lags se justificaron por el cambio de nivel de ene-mar de 2012; en un periodo estable de verano no aportan. Ningún fold de validación cubría jul-ago (riesgo ya advertido).
Fuente consultada: plan §4.1, §8.1 y §8.2. Sin fuente externa.
```

## Ficha 23 — Validación operativa (§8.4)
```text
Tema:            ¿Funcionaría en un caso real?
Responsable:     Joan
Por qué se probó: §8.4 puntos 1 a 6.
Qué se hizo:     notebooks/08_validacion_operativa.ipynb y src/predict.py. Modelo fijo cargado desde models/lgbm_final.joblib. Ruido en el clima (5 niveles, 20 réplicas, semilla 42+réplica,
                 independiente por hora y correlacionado por día), backtest día a día (más un reentrenamiento mensual expansivo como extra), métrica operativa (umbral 20 %, propuesta de Joan),
                 casos límite con predict.py y deriva train/test (KS y PSI).
Resultado:       predict.py reproduce el notebook 07 (178 días, diferencia máxima 5.7e-14); rechaza los 6 días con horas ausentes.
                 Ruido: RMSLE 0.3505 -> 0.3716 (+6.0 %, nivel 2) -> 0.4231 (+20.7 %, nivel 4); sin lags degrada más (+26.6 % en el nivel 4).
                 Backtest: RMSLE diario mediana 0.267, P90 0.475; error del total diario mediana 10.3 %, P90 25.7 %, sesgo -6.9 %.
                 Reentrenar cada mes: 0.3505 -> 0.3469 (-1.0 %).
                 Operativa: subestima > 20 % en 23.2 % de las horas (16.1 % en horas pico); faltante medio de 176 bicicletas en las 139 horas pico con subestimación > 20 %.
                 Casos límite: ninguno falla ni predice negativo; SIN historial (3 lags ausentes) la predicción cae 84.8 %.
                 Deriva: PSI de la demanda 0.223, de lag_168 0.264, de temp 0.213; humedad 0.070 y viento 0.041 estables.
Decisión:        DOCUMENTAR. Se añadió un aviso en predict.py cuando no hay ningún lag. Pendiente: interpolar horas ausentes del pronóstico, un modelo sin lags como respaldo y
                 calibrar los niveles de ruido con pronósticos reales. El umbral de 20 % de la métrica operativa lo define el grupo.
Fuente consultada: plan §8.4. Sin fuente externa.
```

## Ficha 24 — Demostración de uso del modelo con `predict.py` (ilustrativa)
```text
Tema:            Mostrar que el modelo final se usa para predecir, para el informe y las diapositivas
Responsable:     Joan
Por qué se probó: pedido de cierre: una demostración visible de punta a punta; no es una prueba de rendimiento.
Qué se hizo:     notebooks/09_demostracion_prediccion.ipynb con models/lgbm_final.joblib y src/predict.py (el notebook no regenera el modelo: pide ejecutar el 07 si falta).
                 (1) dos días reales del test elegidos con una regla fija (día laborable completo, sin feriado ni clima adverso, con RMSLE diario más cercano a la mediana
                 de julio y de diciembre); (2) un escenario «mañana» sintético (pronóstico e historial escritos a mano, fecha 2013-04-16 fuera del entrenamiento) con entradas
                 inválidas; (3) un caso que falla a propósito (historial incompleto o ausente); (4) una semana de 7 días seguidos (primera semana completa de septiembre).
Resultado:       2012-07-13: RMSLE 0.222, total -13.0 %; 2012-12-12: RMSLE 0.272, total -9.2 %. Sin historial la predicción cae 82.4 % (RMSLE del día 0.22 -> 1.75) y predict.py avisa;
                 sin ayer, -2.6 %. Semana 2012-09-03 a 09-09: RMSLE 0.360, total -11.8 % (martes-viernes 0.19-0.29; feriado 0.58; fin de semana -23.0 % y -27.2 %).
                 Las predicciones de los días reales coinciden con las del notebook 07 (diferencia < 1e-6).
Decisión:        DOCUMENTAR. No cambia nada del modelo. Límites: el clima observado hace de pronóstico (mejor caso, no hay pronósticos reales de 2012 en el dataset),
                 los días del test son solo ilustrativos y el escenario «mañana» es sintético.
Fuente consultada: plan §8.4 punto 4. Sin fuente externa.
```

## Convenciones de las fichas de la Parte II (Sprints 5 a 8)
Fichas 25 a 35 previstas en `docs/plan_sprints_parte2.md` §7. Cada una cita el `run_id` de MLflow (`mlflow.db`, ver `src/tracking.py`). Los resultados usan los mismos folds de la Parte I: las mejoras pequeñas son algo optimistas.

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
                 run_id: `65c899a02ade49c7a328d688d99128b8` (lgbm_semillas) y `e280920e4e464fb1b46c086f4d74001f` (lgbm_xgb); OOF en reports/oof/.
Decisión:        lgbm_semillas CUMPLE la regla de adopción con holgura (mejora en los 5 folds, IC95 excluye el 0): candidato a «LightGBM v2» (propuesta; decide S8-T1).
                 lgbm_xgb cumple la regla por muy poco (mejora 0.0021 frente al mínimo 0.002, y un fold peor) y su IC95 incluye el 0: no es evidencia sólida; sirve como componente del ensamble final (S6-T5).
                 Hipótesis: la ganancia es reducción de varianza (el modelo es sensible a la muestra y a la semilla), no un mejor ajuste; los folds ya se usaron mucho, la cifra es algo optimista.
Fuente consultada: plan Parte II §1 y §3.3; documentación de LightGBM (bagging) y XGBoost. Sin otra fuente externa.
```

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
                 run_id: `c1b63f58f3a44df5bc64d7251517d142` (lgbm_optuna) y `f5867c4b3fa54a52a94fbab7673d4808` (lgbm_optuna_semillas); OOF en reports/oof/.
Decisión:        Ambos CUMPLEN la regla de adopción. El retuning aporta unas 0.002 más que las semillas solas, pero ese margen es del orden del optimismo de buscar y evaluar en los mismos folds,
                 y combinar semillas con los parámetros nuevos no suma (0.3673 frente a 0.3661, el promedio no ayuda cuando ya hay subsample alto y regularización fuerte).
                 Propuesta: DOCUMENTAR y mantener lgbm_semillas como «LightGBM v2» más conservador; lgbm_optuna / lgbm_optuna_semillas quedan como alternativas para S8-T1.
                 No se cambia CONFIG ni el modelo final. Hipótesis: la regularización más fuerte (reg_lambda, menos hojas, min_child_samples alto) ayuda en los folds con pocos datos (f1, f5).
Fuente consultada: documentación de Optuna (TPESampler) y de LightGBM. Sin otra fuente externa.
```

## Ficha 29 — Chronos-2 sin reentrenar (borrador S6-T4; el PO la incorpora a `reports/decisiones.md`)
```text
Tema:            Chronos-2 (amazon/chronos-2, transformer preentrenado) como benchmark sin reentrenar, con clima y calendario como covariables futuras
Responsable:     Joan (ejecutado por agente, revisado por el PO)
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
Registro MLflow: experimento `parte2-validacion`: chronos2 `43d904ecebf24359a9a3cd6ba2cfccec`, chronos2_sin_cov `49737b5b1c4f4beda97b8c850446cfc3`, chronos2_ctx336 `00bdd275c9d84f7baebec9094228524e`.

## Ficha 33 — Monitoreo y política de actualización (S7-T3)
```text
Tema:            Monitoreo simulado de la operación (métricas diarias, PSI, alarmas) y reentrenamiento mensual
Responsable:     Joan (ejecutado por agente, revisado por el PO)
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
                 run_id de MLflow: `74737190f5da425cba83b027788617f1` (experimento parte2-produccion)
Decisión:        PROPUESTA (a aprobar por el grupo): alarma de error con RMSLE diario > 0.475 durante 3 días (sin cambio); PSI > 0.60 durante 7 días
                 solo como indicador informativo (no dispara reentrenamiento); lag_24 sin alarma propia; reentrenamiento mensual como rutina de
                 calendario. Sandy y otros eventos de un solo día se atienden con el respaldo de días análogos (S7-T1), no reentrenando.
                 Limitaciones: el 0.475 salió del backtest del propio test (ficha 23); con 18 meses de historia el PSI no separa estacionalidad de
                 deriva; la mejora mensual es pequeña y desigual (nov y dic empeoran); el 8-10/12 queda sin explicación de calendario.
Fuente consultada: plan §2.3, §2.4 y S7-T3; ficha 23 (backtest y deriva). Regla práctica de PSI (0.1 / 0.25) de la literatura de riesgo de crédito.
```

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
                 run_id (MLflow, experimento parte2-validacion): gru `beceecb407a04b9c9d92801c8bb15317`, gru_sin_hist `25d51c98520d4277b68338cc8d9832a8`, gru_con_yr `1617236a6b204af88091ac34236af84f`.
Decisión:        DESCARTAR la GRU como modelo del sistema: peor que LightGBM en 3 de 5 folds y en la media (0.4563 vs 0.3732), no cumple la regla de adopción y su IC95 % excluye el 0 en contra. Ni siquiera con yr (0.4190).
                 Resultado negativo previsto por el plan: con 240 a 485 días de entrenamiento por fold, la red tiene pocos datos y LightGBM, con lag_24/168/336 ya calculados, es difícil de superar. Gana solo en los folds 1 y 2.
                 Se mantiene como componente posible (no recomendado) y como fuente de embeddings para S6-T6. Propuesta para S6-T5: la GRU no mejora el ensamble LightGBM + Chronos-2 de forma apreciable (0.3549 vs 0.3565).
Corrección:      Corrección del PO: la exclusión de yr se decidió leyendo mal qué OOF correspondía a cada variante. Con todas las categóricas (gru_con_yr, 0.4190) la GRU es mejor en los 5 folds que excluyendo yr (gru, 0.4563); el sesgo del fold 3 es casi igual en ambas. Por eso la GRU de referencia para S6-T5 y S6-T6 es gru_con_yr. No cambia la decisión de descartar la GRU como modelo del sistema.
Fuente consultada: Cho et al. 2014 (GRU); Guo y Berkhahn 2016 (embeddings de entidad); documentación de PyTorch (nn.GRU, nn.Embedding). Plan Parte II §1, §2.1, §2.2 y §3.3.
```

## Ficha 28 — TCN (CNN 1D causal) con embeddings de entidad (borrador S6-T3; el PO la incorpora a `reports/decisiones.md`)
```text
Tema:            TCN en PyTorch (embeddings de entidad + codificador convolucional causal dilatado del historial de 336 h + MLP por hora) con el mismo protocolo que la GRU, para pronosticar las 24 h del día siguiente
Responsable:     Joan (ejecutado por agente, revisado por el PO)
Por qué se probó: plan Parte II S6-T3: comparar una arquitectura convolucional con la GRU (ficha 27) y con LightGBM bajo el mismo protocolo; la TCN entrena más rápido que una recurrente y es el segundo modelo de deep learning previsto.
Qué se hizo:     src/dl/modelos.py (TCNDemanda), src/dl/entrenar.py (clave de configuración "arquitectura": "gru" | "tcn", función crear_modelo), tests/test_dl_modelos.py y notebooks/11_deep_learning.ipynb (secciones 9.1 a 9.8, ejecutado, CPU, torch 2.15.0+cpu).
                 Protocolo get_cv(gap=24), 7 300 filas de validación (contrato OOF, validar_oof OK). Mismos datos (src/dl/datos.py), mismo escalador por fold, mismo early stopping (último 10 % cronológico de los días de train) y mismo bucle que la GRU.
                 Arquitectura: embeddings de entidad (dim min(8,(card+1)//2)) de las categóricas de fut_cat + clima (4) -> vector por hora y cabeza MLP([h, vector de la hora]) (64 -> 1) para cada una de las 24 horas, idénticos a la GRU.
                 Solo cambia el codificador del historial (336, 2): dropout 0.1 -> conv 1x1 a 32 canales -> 7 bloques residuales (2 convoluciones causales kernel 3 + ReLU + dropout 0.1 cada una; dilataciones 1, 2, 4, 8, 16, 32, 64; campo receptivo 509 h >= 336)
                 -> h = [último paso (32), promedio global sobre las 336 h (32)] = 64. 50 841 parámetros (la GRU: 20 279). Sesgo de salida iniciado en la media de y de los días de ajuste.
                 Variante única de la tarea: tcn = configuración de gru_con_yr (las 9 categóricas, Adam lr 1e-3, weight_decay 1e-4, batch 32, máx. 200 épocas, paciencia 15, semillas 1, 2, 3 promediadas en log). Por decisión del PO la GRU de referencia es gru_con_yr (0.4190), no gru (0.4563).
                 Variante opcional (sobró tiempo): tcn_sin_yr (sin el embedding de yr), comparable con gru. Config en reports/parte2/S6-T3_params.json; OOF en reports/oof/tcn.csv y tcn_sin_yr.csv; detalle por semilla y fold en reports/parte2/S6-T3_detalle_<variante>.json.
                 Generalizar el bucle no cambió la GRU: una corrida real (fold 1, semilla 1, 3 épocas) da exactamente la misma predicción antes y después (np.array_equal), y una prueba (test_gru_sigue_dando_lo_mismo_tras_generalizar_el_bucle) fija sus pérdidas por época.
                 Pruebas de la TCN: forma de salida, campo receptivo de 509 h (la primera hora de la ventana llega al último paso; con dilataciones 1, 2, 4 no), causalidad (cambiar la ventana desde t no altera las columnas anteriores), reproducibilidad por semilla.
                 Bootstrap por días: 2 000 réplicas, semilla 42, sobre las 7 300 filas (diferencia de RMSLE global, variante − referencia).
Resultado:       RMSLE por fold (f1..f5) y media ± std | vs LightGBM (mejora = lgbm − variante) | folds peor | regla | bootstrap (variante − lgbm, IC95%)
                 lgbm (referencia)   0.3902 0.4311 0.4117 0.3412 0.2916 | 0.3732 ± 0.0566
                 lgbm_semillas       0.3851 0.4287 0.4037 0.3372 0.2873 | 0.3684 ± 0.0564
                 gru_con_yr          0.3729 0.4095 0.6445 0.3683 0.3000 | 0.4190 ± 0.1321 | −0.0459 | 3 | NO cumple
                 tcn                 0.3928 0.4317 0.5403 0.3738 0.2768 | 0.4031 ± 0.0956 | −0.0299 | 4 | NO cumple | +0.0355 [+0.0223, +0.0488]   (vs lgbm_semillas: +0.0402 [+0.0265, +0.0536]; vs gru_con_yr: −0.0233 [−0.0337, −0.0117])
                 tcn_sin_yr          0.3839 0.4199 0.5364 0.3953 0.2985 | 0.4068 ± 0.0857 | −0.0336 | 3 | NO cumple | +0.0374 [+0.0243, +0.0507]   (vs tcn: +0.0019 [−0.0023, +0.0061]; vs gru: −0.0564 [−0.0674, −0.0459])
                 tcn frente a gru_con_yr: mejora media 0.0160, pero solo por f3 (0.5403 vs 0.6445) y f5; en f1, f2 y f4 la TCN es peor (3 folds peor). Correlación de errores log tcn-gru_con_yr 0.95; tcn-lgbm_semillas 0.79; tcn-chronos2 0.61.
                 Variación entre semillas (media de los 5 folds de cada semilla suelta): tcn 0.4424 / 0.4186 / 0.3921 (media 0.4177 ± 0.0252; promediar las 3 en log gana 0.0146); tcn_sin_yr 0.4379 / 0.4199 / 0.3952; gru_con_yr 0.4694 / 0.4242 / 0.4270 (media 0.4402 ± 0.0253; gana 0.0212).
                 RMSE / MAE medios (tcn vs lgbm): 66.1 / 44.3 vs 60.7 / 38.5. Error por tramo horario: la TCN es peor que LightGBM en todos (0-5 h 0.463 vs 0.441; 6-9 h 0.434 vs 0.396; 10-16 h 0.379 vs 0.324; 17-20 h 0.390 vs 0.356; 21-23 h 0.375 vs 0.352); sesgo global en log −0.122 vs −0.088 (subpredice).
                 Fold 3: la TCN saca 0.5403 (LightGBM 0.4117; gru_con_yr 0.6445) con sesgo −0.39 en log desde el 1 de enero de 2012 (LightGBM −0.21; GRU −0.54). Misma hipótesis de la ficha 27 (el nivel de demanda de 2012 supera lo visto en 2011); la convolución lo extrapola mejor que la GRU y peor que los lags de LightGBM. No se ajustó nada mirando ese fold.
                 Ensambles diagnósticos (promedio en log, sin pesos; solo para S6-T5): lgbm_semillas + tcn 0.3669 (sin mejora sobre lgbm_semillas: +0.0004 [−0.0067, +0.0072]); lgbm_semillas + chronos2 0.3565; lgbm_semillas + chronos2 + tcn 0.3482 (1 fold peor que lgbm, mejora 0.0250; vs lgbm −0.0261 [−0.0358, −0.0172]; vs lgbm_semillas −0.0214 [−0.0309, −0.0128]; vs la pareja con chronos2 −0.0076 [−0.0138, −0.0011]; mejor que la pareja en 4 de 5 folds, todos menos el 3).
                 Tiempos (CPU, 8 hilos de torch, CPU compartida con otros procesos): tcn 1 467 s para 15 redes (98 s por red; 38 a 131 épocas, nunca se llegó al máximo de 200), tcn_sin_yr 1 172 s; inferencia de todos los días de validación (5 folds x 3 semillas) 0.2 s; un día suelto 2 a 3 ms por red. Dentro del presupuesto de 40 min: se conservaron las 3 semillas.
                 run_id (MLflow, experimento parte2-validacion): tcn `c8a9abe72b69414e9714ff65fd587e9c`, tcn_sin_yr `05029a0df04d40ff974ab2a4663f6b7d`.
Decisión:        DESCARTAR la TCN como modelo del sistema: peor que LightGBM en 4 de 5 folds y en la media (0.4031 vs 0.3732), no cumple la regla de adopción y su IC95 % excluye el 0 en contra. Mejora a la GRU de referencia (−0.0233 [−0.0337, −0.0117]) pero esa ventaja viene del fold 3 y de f5.
                 Mismo resultado negativo previsto por el plan: pocos días de entrenamiento por fold y LightGBM con lag_24/168/336 ya calculados es difícil de superar. Con la TCN el embedding de yr casi no importa (tcn_sin_yr indistinguible de tcn), a diferencia de la GRU.
                 Se mantiene como componente posible (no recomendado por sí sola) y como segunda fuente de embeddings (TCNDemanda.embedding_dia, pesos_embeddings) para S6-T6. Propuesta para S6-T5: evaluar lgbm_semillas + chronos2 + tcn frente a lgbm_semillas + chronos2 con bootstrap por días (0.3482 vs 0.3565 en el diagnóstico, algo optimista por usar los mismos folds); no sumar gru_con_yr además (errores 0.95 correlacionados con la TCN).
Fuente consultada: Bai, Kolter y Koltun 2018 (TCN: convoluciones causales dilatadas con bloques residuales); van den Oord et al. 2016 (WaveNet, dilataciones); Guo y Berkhahn 2016 (embeddings de entidad); documentación de PyTorch (nn.Conv1d). Plan Parte II §1, §2.1, §2.2 y §3.3.
```
Nota del PO:     Como componente, lgbm_semillas + chronos2 + tcn da 0.3482 en OOF (1 fold peor que lgbm). Es el candidato principal para S6-T5, que decide con su propio protocolo; la cifra es optimista porque se eligió con los mismos folds. No se suma gru_con_yr (correlación de errores 0.95 con la TCN).

## Ficha 31 — Embeddings y clustering de dias (borrador S6-T6; el PO la incorpora a `reports/decisiones.md`)
```text
Tema:            Embeddings de entidad y del dia (estado oculto de la GRU, autoencoder) frente a una referencia de calendario simple; clustering y eleccion de la representacion para dias analogos (S7-T1)
Responsable:     Joan (ejecutado por agente, revisado por el PO)
Por qué se probó: plan Parte II §1 (embeddings y representaciones) y S6-T6: ver si la GRU aprende estructura util (horas, tipo de dia, clima) y elegir, sin mirar el test, el vector del dia que usara el kNN de S7-T1.
Qué se hizo:     src/dl/embeddings.py y notebooks/13_embeddings.ipynb (ejecutado). GRU de referencia gru_con_yr (ficha 27 «Correccion»: 9 categoricas), semilla 1, entrenada con TODOS los dias de train hasta 2012-06-30 (492 de ajuste + 55 de early stopping, mejor epoca 24, 354 s); guardada en models/dl/gru_embeddings.pt (no versionado).
                 Representaciones del dia, todas con lo conocido a las 00:00: (a) h = estado oculto del codificador del historial de 336 h (64); (b) dia completo = h + promedio de los 24 vectores de hora futura (embeddings de entidad + clima del dia) (101); (c) autoencoder denso 16-128-16 con historial 336 h + clima 24 h + weathersit + calendario del dia, perdida MSE con el mismo peso por bloque, early stopping con los mismos 55 dias (16); (d) referencia de calendario simple sin aprendizaje: clima medio, fraccion de horas por weathersit, dia de la semana, laborable, feriado, estacion, mes (22). Los 14 primeros dias de 2011 tienen historial incompleto (marcados). Todo se estandariza con los dias de train con historial completo (533).
                 Control de fuga: GRU, autoencoder, escalado, estandarizacion, K-Means y UMAP ajustados solo con dias <= 2012-06-30; jul-dic 2012 solo se transforma. Metrica proxy: para los ultimos 60 dias de train (2012-05-02 a 2012-06-30), 7 vecinos por coseno solo entre dias anteriores con historial completo, perfil medio de los vecinos reescalado por nivel(dia)/nivel(vecino) (media de las 168 h previas), RMSLE agrupado sobre las horas con dato. Para que los dias evaluados no hayan sido vistos por la red, esta metrica usa GRU y autoencoder entrenados solo con dias hasta 2012-04-30 (semillas 1 y 2) y estandarizacion con esos dias; el CSV exportado usa los modelos finales.
                 Clustering: K-Means n_init=10, k 2-8, silueta euclidea sobre 533 dias; estabilidad como la ficha 11 (ARI con semillas, 20 bootstrap, ajuste solo con 2011). UMAP 2D (15 vecinos, min_dist 0.1, coseno) ajustado con train. Embeddings de entidad: PCA 2D y cosenos.
Resultado:       Embeddings de entidad (gru_con_yr): hr_workingday no separa laborables de no laborables (silueta por etiqueta 0.008; coseno medio misma hora 0.05; 0.21-0.31 a las 10-19 h, -0.29 a las 20-23 h); hr no ordena las horas por demanda en 2D (|corr| PC1 0.04, PC2 0.26) y pico-pico 4.57 vs pico-valle 4.14 (las horas pico no quedan juntas); weathersit (dim 2): distancias 1.6-2.5, coseno sin interpretacion. Hay informacion redundante (workingday, holiday y weekday entran por separado), asi que no se lee una estructura limpia.
                 Silueta K-Means (mejor k) | k=2..8: gru_h 0.588 (k=2); gru_dia_completo 0.413 (k=2); autoencoder 0.166 (k=2); calendario 0.184 (k=4); Parte I 0.18 (sobre horas, no comparable estrictamente). Los grupos de gru_h y dia completo (k=2) separan dias frios/baja demanda (2 490 bicis/dia, 13 C, 64 % invierno) de calidos (4 720, 23 C): estacion y nivel, no tipo de dia (% laborables igual, 67-69 %).
                 Estabilidad (ARI, k=2 / k=4): gru_h bootstrap 0.977 / 0.883, 2011->todo 0.969 / 0.609; dia completo 0.978 / 0.777, 1.000 / 0.567; autoencoder 0.881 / 0.389, 0.955 / 0.296; calendario 0.906 / 1.000, 0.761 / 1.000.
                 Metrica proxy (RMSLE de 60 dias, k=7; media de semillas 1 y 2): calendario simple 0.3277; autoencoder 0.3402 (+0.0122, IC95 bootstrap por dias [-0.0063, +0.0305] frente al calendario); GRU dia completo 0.3550 (+0.0270 [+0.0082, +0.0476]); GRU h 0.4377 (+0.1101 [+0.0671, +0.1572]); perfil de los 7 dias previos sin vecinos 0.5816. Estable entre semillas (autoencoder 0.3348/0.3455, GRU dia completo 0.3538/0.3562) y con k = 5, 7, 10.
                 Tiempos (CPU compartida): GRU completa 354 s; GRUs del proxy 313 s y 808 s; autoencoder 7-10 s; UMAP x4 26 s; K-Means 3 s; estabilidad 18 s.
Decisión:        La representacion con mejor metrica proxy es la REFERENCIA DE CALENDARIO SIMPLE (0.3277); entre las aprendidas, el autoencoder (0.3402, no distinguible del calendario). Resultado negativo respecto a la hipotesis del plan: con el reescalado al nivel reciente, el estado oculto de la GRU no aporta a los dias analogos y por si solo es la peor opcion. Se exporta reports/parte2/embeddings_dia.csv con la representacion elegida por el criterio (calendario, 22 columnas estandarizadas con train, 731 filas, marcas historial_incompleto y es_train) y, como alternativa para S7-T1, reports/parte2/embeddings_dia_aprendido.csv (autoencoder, 16 columnas). Propuesta a S7-T1: usar el calendario como vector de partida y el autoencoder como variante; la decision queda al PO. La GRU se mantiene solo como fuente de los embeddings de entidad. Limitaciones: 60 dias de evaluacion y una sola ventana (mayo-junio 2012); semilla unica en el CSV final.
                 run_id (MLflow, parte2-validacion, embeddings_dia): `a5ce1e24f7104cab9db7de1fd11b7487`.
Fuente consultada: McInnes et al. 2018 (UMAP); Guo y Berkhahn 2016 (embeddings de entidad); documentacion de scikit-learn (KMeans, silhouette_score, adjusted_rand_score); fichas 11 y 27.
```
Decisión del PO: S7-T1 usa el autoencoder (embeddings_dia_aprendido.csv) como representación principal y el calendario como referencia: empatan en la métrica proxy y el autoencoder es la representación aprendida que pide el punto de embeddings. S7-T1 compara ambos con su propia métrica (respaldo frente a 0.4549 de LightGBM sin lags) y esa comparación decide; queda en la ficha 32.

﻿## Ficha 30 — Ensamble final de validación (borrador S6-T5; el PO la incorpora a `reports/decisiones.md`)
```text
Tema:            Promedio en escala log de lgbm_semillas, Chronos-2 y TCN (con pesos iguales o anidados) frente a LightGBM, solo sobre los OOF
Responsable:     Joan (ejecutado por agente, revisado por el PO)
Por qué se probó: plan Parte II S6-T5: las fichas 25, 27, 28 y 29 dejaron componentes que por separado no mejoran (Chronos-2, TCN) o mejoran poco (lgbm_semillas); sus errores están poco correlacionados (0.60 a 0.79 con lgbm_semillas) y el promedio en log podría aprovechar esa diversidad.
Qué se hizo:     src/ensamble.py (combinar_log, alinear_oof con assert de filas, pesos_anidados, bootstrap_dif), tests/test_ensamble.py y notebooks/11_deep_learning.ipynb sección 10 (ejecutada con nbclient). Sin reentrenar nada y sin tocar el test.
                 Combinación: expm1(sum w_i * log1p(pred_i)), w_i >= 0, suma 1. Pesos anidados: los del fold k minimizan el RMSLE en los folds 1..k-1 (SLSQP); fold 1 con pesos iguales. Una prueba verifica que alterar los folds k y posteriores no cambia los pesos del fold k.
                 Candidatos (fijados antes de mirar resultados, sin agregar otros): A lgbm_semillas; B lgbm_semillas+chronos2 (iguales); C lgbm_semillas+chronos2+tcn (iguales); D igual que C con pesos anidados; E lgbm_semillas+tcn (iguales, aísla la TCN).
                 Bootstrap por días: 2 000 réplicas, semilla 42, diferencia de RMSLE global sobre las 7 300 filas. OOF del elegido en reports/oof/ensamble.csv (validar_oof OK); parámetros en reports/parte2/S6-T5_params.json; costos en S6-T5_costo.json (scripts/medir_costo_S6_T5.py).
Criterio de elección (escrito antes de la tabla):
                 Orden de simplicidad A < B, E < C < D; la siguiente alternativa más simple de A es LightGBM, de B y E es A, de C es B y de D es C. Elegir el más simple entre los que cumplen la regla de adopción frente a LightGBM (mejora >= 0.002, peor en <= 1 fold) y cuyo IC95 % frente a su alternativa más simple excluye el 0 a favor; si no, el más simple.
                 Aclaración hecha al ver los resultados: esa lectura literal se cumple trivialmente en A (su comparación es contra LightGBM) y no discrimina, por lo que se calculó también una lectura escalonada (partir de A; subir solo si cumple la regla y su IC95 % frente al elegido hasta ese momento excluye el 0). Se reportan ambas; la propuesta usa la escalonada.
Resultado:       RMSLE por fold (f1..f5) y media ± std | mejora vs lgbm | folds peor que lgbm | regla
                 lgbm (referencia)   0.3902 0.4311 0.4117 0.3412 0.2916 | 0.3732 ± 0.0566
                 A lgbm_semillas     0.3851 0.4287 0.4037 0.3372 0.2873 | 0.3684 ± 0.0564 | +0.0048 | 0 | cumple
                 B + chronos2        0.3675 0.4001 0.3606 0.3569 0.2973 | 0.3565 ± 0.0372 | +0.0167 | 2 (f4, f5) | NO cumple
                 C + chronos2 + tcn  0.3496 0.3902 0.3769 0.3491 0.2752 | 0.3482 ± 0.0445 | +0.0250 | 1 (f4) | cumple
                 D C con anidados    0.3496 0.3907 0.3795 0.3438 0.2746 | 0.3476 ± 0.0453 | +0.0255 | 1 (f4) | cumple
                 E + tcn             0.3671 0.4101 0.4507 0.3394 0.2673 | 0.3669 ± 0.0699 | +0.0062 | 1 (f3 muy peor que A) | cumple
                 Bootstrap (primero - segundo, IC95 %): A-lgbm -0.0048 [-0.0068, -0.0027]; B-lgbm -0.0186 [-0.0312, -0.0058]; C-lgbm -0.0261 [-0.0358, -0.0172]; D-lgbm -0.0266 [-0.0360, -0.0178]; E-lgbm -0.0044 [-0.0114, +0.0024].
                 Frente a lgbm_semillas: B -0.0138 [-0.0262, -0.0018]; C -0.0214 [-0.0309, -0.0128]; D -0.0218 [-0.0310, -0.0137]; E +0.0004 [-0.0067, +0.0072] (la TCN sola no aporta).
                 C - B -0.0076 [-0.0138, -0.0011] (la TCN aporta sobre B); D - C -0.0005 [-0.0018, +0.0008] (los pesos anidados no aportan); C - E -0.0217 [-0.0301, -0.0129] (Chronos-2 es el aporte principal).
                 Elección: lectura literal -> A (también elegible C; D y E no, sus IC incluyen el 0); lectura escalonada: B no cumple la regla, E no reemplaza a A, C reemplaza a A (-0.0214 [-0.0309, -0.0128]), D no reemplaza a C -> C.
                 Pesos anidados de D (lgbm_semillas / chronos2 / tcn) por fold evaluado: f1 0.333/0.333/0.333 (iguales); f2 0.361/0.280/0.359; f3 0.357/0.303/0.340; f4 0.486/0.359/0.155; f5 0.565/0.312/0.122. Con los 5 folds (ilustrativo, optimista): 0.564/0.288/0.148. El peso de la TCN baja de 0.36 a 0.12 al ver el fold 3, donde la TCN falla: inestable, y no mejora a C.
                 Por tramo horario (RMSLE, lgbm / A / C): 0-5 h 0.441 / 0.434 / 0.435; 6-9 h 0.396 / 0.392 / 0.339; 10-16 h 0.324 / 0.323 / 0.307; 17-20 h 0.356 / 0.351 / 0.317; 21-23 h 0.352 / 0.345 / 0.314. La ganancia está de día y tarde; de madrugada Chronos-2 (0.674) pierde y el ensamble solo empata. Sesgo global en log: lgbm -0.088, A -0.084, C -0.023.
                 Folds: C mejora a lgbm en f1, f2, f3 y f5 y es peor en f4 (0.3491 vs 0.3412); frente a B es peor solo en f3 (0.3769 vs 0.3606).
Costo de producción (candidato C; entrenado hasta 2012-12-31, S8 lo entrena; medido en CPU con un día de ejemplo de validación, 2 y 8 hilos):
                 lgbm_semillas: 5 LightGBM (1.59 MB c/u, ~8 MB), 13 ms por día cada uno (~65 ms los 5). TCN: 3 redes (50 841 parámetros, 0.22 MB c/u), 1.4 ms por día cada una + 2 ms de preparación; entrenarlas costó ~98 s por red en la validación (~5 min las 3). Chronos-2: sin entrenar, 119 M parámetros (478 MB en memoria; ~456 MB en disco), carga 1.0 s, 0.70 s por día con 2 hilos y 0.36 s con 8.
                 Total C: ~0.8 s por día con 2 hilos (≈6 s una semana encadenada en la pestaña «Próxima semana», que repite Chronos-2 7 veces). Cabe en un Space CPU básico (2 vCPU, 16 GB) en tiempo y memoria; el costo real es de despliegue: requirements-space.txt con torch y chronos-forecasting y ~0.5 GB de pesos. A solo necesita LightGBM.
Decisión:        PROPUESTA al PO (S8-T1 congela): candidato C (lgbm_semillas + chronos2 + tcn, pesos iguales): cumple la regla (mejora 0.0250, 1 fold peor), IC95 % frente a lgbm y a lgbm_semillas excluye el 0 y gana a B y a E. D se descarta (sin ganancia, pesos inestables). Alternativa conservadora: A (lectura literal; ganancia 0.0048 sin torch ni Chronos-2).
                 Atención: (1) los folds ya se usaron mucho y el clima observado se usa como pronóstico, lo que favorece a Chronos-2; la cifra es algo optimista; (2) C es peor que lgbm en el fold 4 (0.3491 vs 0.3412); (3) la TCN sola es mala en el fold 3 y empeora a E, pero en C ayuda a 4 de 5 folds frente a B; (4) los modelos de producción deben entrenarse con la misma receta (S8) y Chronos-2 no cambia al reentrenar.
Fuente consultada: plan Parte II §2.1, §3.3 y S6-T5; fichas 25, 27, 28 y 29. Sin otra fuente externa.
```
Registro MLflow: run_id `f7d2e10589f642a698e5613748077e51` (parte2-validacion, ensamble).
Decisión del PO: se acepta la lectura escalonada del criterio (subir de candidato solo si cumple la regla y su IC frente al elegido excluye el 0), que era la intención del enunciado. Candidato: C. S8-T1 lo congela; si el hosting no admite torch y Chronos-2, la app usa lgbm_semillas y C queda como resultado del informe.

## Ficha 32 — Dias analogos como respaldo (borrador S7-T1; el PO la incorpora a `reports/decisiones.md`)
```text
Tema:            Prediccion del dia por dias analogos (kNN coseno sobre el vector del dia) como respaldo cuando faltan los lags
Responsable:     Joan (ejecutado por agente, revisado por el PO)
Por qué se probó: plan Parte II §1 (recuperacion semantica) y S7-T1: ver si el perfil medio de los dias mas parecidos supera al LightGBM sin lags (0.4562 con get_cv(gap=24); 0.4549 es la misma cifra con gap=0) en el escenario «sin ningun lag», y elegir la representacion del dia (decision del PO de la ficha 31: autoencoder como principal, calendario como referencia, decide la comparacion).
Qué se hizo:     src/analogos.py (PredictorAnalogos con la interfaz Predictor de servicio, NearestNeighbors coseno, k=7, solo dias anteriores con historial completo, candidatos tomados del historial entregado), scripts/generar_oof_analogos.py, notebooks/14_dias_analogos.ipynb (ejecutado), tests/test_analogos.py.
                 OOF con get_cv(gap=24): por fold, autoencoder, escalado y estandarizacion ajustados SOLO con el train del fold (early stopping con su ultimo 10 %); candidatos = dias del train del fold (nunca dias de la ventana de validacion). Escenario sin lags: el bloque de historial del autoencoder entra en 0 en el dia a predecir y en los candidatos. k fijado en 7 (como el proxy de S6-T6), sin elegirlo con los folds; 5 y 10 solo como sensibilidad.
                 Reescalado (maximo dos variantes): «ninguno» (el nivel sale de los propios analogos) y «nivel_corte» (cada analogo por nivel(dia)/nivel(analogo); sin demanda reciente el nivel del dia es la semana de 168 h que termina en el ultimo dato de train del fold, hasta 61 dias de antiguedad). Como referencia se midio «nivel_reciente» (demanda hasta las 23 h del dia anterior, igual que el proxy de S6-T6): NO es sin lags y no entra en la decision. Se eligio nivel_corte por mejor media entre las dos representaciones (0.6025 frente a 0.6059).
Resultado:       RMSLE por fold f1..f5 | media ± std
                 lgbm_sin_lags (regenerado)  0.3821 0.4395 0.7786 0.4061 0.2747 | 0.4562 ± 0.1905
                 analogos_calendario         0.4819 0.5288 0.7177 0.4574 0.3466 | 0.5065 ± 0.1357  (peor en 4 de 5 folds; mejor en el fold 3)
                 analogos_autoencoder        0.6771 0.7485 0.8939 0.6688 0.5044 | 0.6986 ± 0.1412  (peor en 5 de 5)
                 Bootstrap por dias (2 000 replicas, semilla 42), diferencia de RMSLE: calendario - autoencoder -0.1891 IC95 [-0.2125, -0.1679]; calendario - lgbm_sin_lags +0.0338 [+0.0067, +0.0617]; autoencoder - lgbm_sin_lags +0.2229 [+0.1958, +0.2515].
                 Variantes (media de 5 folds, calendario / autoencoder sin historial): ninguno 0.5246 / 0.6872; nivel_corte 0.5065 / 0.6986; nivel_reciente (referencia, usa demanda) 0.4231 / 0.6556. Autoencoder con el vector completo (con historial, referencia): ninguno 0.4652, nivel_corte 0.5249, nivel_reciente 0.4434. k=5/7/10 (calendario): 0.5076 / 0.5065 / 0.5096; autoencoder 0.7040 / 0.6986 / 0.6895. Semillas del autoencoder 1/2/3: 0.6986 / 0.6968 / 0.6953.
                 Ejemplos (notebook 14, con historial hasta el dia anterior): dia normal 2012-05-16 RMSLE 0.270, feriado 2012-05-28 0.361 (analogos: otros feriados y lunes), dia lluvioso 2012-04-22 1.494 (los analogos lluviosos son pocos y de otro nivel).
Decisión:        Representacion: CALENDARIO (mejor RMSLE y el IC de la diferencia con el autoencoder excluye 0, asi que no se aplica la regla del PO a favor del autoencoder). Respaldo del sistema cuando no hay NINGUN lag: el LightGBM sin lags (0.4562), mejor que los analogos (+0.0338, IC95 excluye 0). Los analogos no cumplen la regla de adopcion frente al LightGBM sin lags. Se conservan como explicacion («dias parecidos en condiciones», reports/app/analogos.csv, representacion calendario, 716 dias con analogos: los primeros 15 dias de 2011 no tienen candidatos con historial completo) y como respaldo parcial cuando hay historial pero no los lags exactos (con demanda reciente el calendario llega a 0.4231, aunque eso es una referencia y no reemplaza al LightGBM con lags, 0.3732).
Limitaciones:    (1) El autoencoder sin historial queda fuera de su distribucion de entrenamiento (se entreno con historial): su mala cifra mide ese escenario, no el valor del autoencoder con historial. (2) Los vectores exportados (usados por PredictorAnalogos para dias del dataset) incluyen el historial del dataset; la tabla analogos.csv es descriptiva y su autoencoder/estandarizacion vieron dias de train. (3) Un dia fuera de 2011-2012 da ValueError: falta guardar el autoencoder o calcular el vector de calendario para fechas nuevas. (4) fold 3 (invierno 2012) es el peor para todos; el nivel de corte envejece hasta 61 dias.
                 run_id (MLflow, parte2-validacion, analogos_calendario / analogos_autoencoder / lgbm_sin_lags): analogos_calendario `eebb85350bb84d4dadec1a15adb4d364`, analogos_autoencoder `1473acb6dadf429aa089d1264eaded50`, lgbm_sin_lags `cd290352024b4cfa97a91e088b4415b5`.
Fuente consultada: ficha 31 (representaciones y proxy), ficha 7 (LightGBM sin lags, 0.4562 con gap=24), documentacion de scikit-learn (NearestNeighbors).
```
Decisión del PO: respaldo del sistema cuando faltan todos los lags = LightGBM sin lags (hay que guardarlo e integrarlo en servicio). Los análogos (calendario) se usan como explicación en la app (modo «parecidos en condiciones» de S7-T2). La preferencia previa por el autoencoder no aplica: la comparación decidió. Cifra de referencia corregida: 0.4562 con gap=24 (0.4549 era con gap=0).

# Nota S7-T4: simulador «después del dataset»

Decisiones de diseño para revisar (no se tocaron `decisiones.md` ni el plan):

1. **Curva diurna con todo 2011-2012.** El simulador usa el modelo de producción (entrenado con todo el dataset), así que la forma
   horaria de temperatura, humedad y viento se calcula con los dos años. `clima.curvas_diurnas(hasta=...)` permite limitarla a
   2012-06-30. No hay fuga: el simulador pronostica 2013.
2. **Humedad y viento del ingreso son medias del día**; la temperatura es mínima y máxima (la curva llega exactamente a ambos).
3. **atemp** por regresión lineal sobre temp, humedad y viento (R² 0.977, error típico 1.3 °C); se excluyen 2 horas con atemp = 0.
4. **Feriados** de EE. UU. con regla de observancia más el Día de la Emancipación de D. C. (16/04), porque el dataset también lo marca.
   Coinciden exactamente con la columna `holiday` de 2011-2012.
5. **«Nevada» usa weathersit 3** (el dataset solo tiene 3 horas con weathersit 4) y temperaturas bajo 0.8 °C, así que se muestra
   el aviso de extrapolación.
6. **Banda = predicción x (1 ± err_total_media)** por día de horizonte, de `error_horizonte_todos.csv` (ventanas de 7 días que
   empiezan en cualquier día de la validación, <= 2012-06-30; los inicios se solapan, `n_semanas` cuenta ventanas). Es el error
   típico, no un intervalo; el sesgo medio en validación es negativo (el modelo se queda corto, cerca de -11 %), y se avisa en la pestaña.
   Esa banda sale de modelos de evaluación por fold, no del de producción.
7. **Comparación con 2012:** mismo día de la semana 52 semanas antes (364 días): 01/01/2013 contra 03/01/2012.
8. **Predictor fijo `lgbm` de producción.** Cuando el ensamble tenga versión de producción basta cambiar `PREDICTOR` en
   `app/pestanas/simulador.py` (o agregar un selector como en «Próxima semana»).
9. **No se tocó `src/servicio.py`.** Todo lo nuevo vive en `src/clima.py` y en la pestaña. Se reutilizan `cargar_predictor`,
   `pronosticar_semana`, `datos_dia` y `ultimo_historial`.

Revisión del PO: se aceptan las decisiones; la banda simétrica se cambia por una asimétrica con cuantiles del error firmado en S8-T4.

## Ficha 34 — Candidato congelado para la evaluación final (S8-T1)
```text
Tema:            Congelar, solo con validación, el modelo que se evaluará una única vez en el test (S8-T2) y el modelo de producción de la app
Responsable:     Joan (decisión aprobada por el equipo; redactada por el PO)
Fecha:           2026-12-09, antes de cualquier métrica agregada del test de la Parte II
Por qué:         Plan Parte II S8-T1: después de esta ficha el candidato no cambia, para que la cifra de test sea honesta.
Evidencia (validación, OOF de get_cv(gap=24), 5 folds, 7 300 filas):
                 lgbm (Parte I)                  0.3732 ± 0.0566                         run 8337348ebdc8416a8ad6ba24d5258ab0
                 lgbm_semillas (ficha 25)        0.3684 ± 0.0564  0 folds peor, cumple
                 lgbm + chronos2 (ficha 29/30)   0.3565           2 folds peor, no cumple
                 C = lgbm_semillas + chronos2 + tcn, pesos iguales en log (ficha 30)
                                                 0.3482 ± 0.0445  1 fold peor (f4), cumple; IC95 vs lgbm [−0.0358, −0.0172], vs lgbm_semillas [−0.0309, −0.0128], vs B [−0.0138, −0.0011]
                                                 run f7d2e10589f642a698e5613748077e51
                 Descartados como modelo propio: GRU (ficha 27), TCN sola (28), Chronos-2 solo (29), pesos anidados (30, sin ganancia e inestables), análogos (32).
Decisión:        1) CANDIDATO DE EVALUACIÓN = C (lgbm_semillas + chronos2 + tcn, pesos iguales 1/3 en escala log, componentes entrenados con train hasta 2012-06-30: models/lgbm_semillas.joblib, models/dl/tcn.pt, amazon/chronos-2 sin reentrenar; respaldo lgbm_sin_lags por hora).
                    En S8-T2 se evalúa una sola vez en el test (jul-dic 2012) frente al LightGBM de la Parte I (0.3505) con las mismas métricas y análisis de errores; como referencias secundarias, en la misma pasada, lgbm_semillas y lgbm.
                 2) MODELO DE PRODUCCIÓN (app, simulador 2013, monitoreo) = LightGBM (models/prod/lgbm.joblib, run 86030eea91d84cc68e1466e39661077f), con respaldo lgbm_sin_lags de producción.
                    Razones: Chronos-2 necesita el contexto de demanda y clima del dataset y no puede pronosticar 2013; el ensamble pide torch, chronos-forecasting, ~0.5 GB de pesos y ~1 GB de RAM, que no caben en el plan gratuito de Render (512 MB); y la diferencia frente a LightGBM en producción no se puede verificar sin datos posteriores a 2012.
                    En S8-T3 se puede reentrenar lgbm_semillas hasta 2012-12-31 como mejora menor de producción solo si no cambia el contrato de servicio; no cambia el candidato de evaluación.
Reglas:          No se agregan componentes, pesos ni ajustes después de esta ficha. Si el test sale peor que la Parte I, se reporta tal cual; no se vuelve a elegir mirando el test.
Riesgos:         La cifra 0.3482 es algo optimista (los folds se usaron muchas veces para elegir) y el test cubre otra estación (jul-dic) con el salto de demanda de 2012; el clima observado se usa como pronóstico, lo que favorece a Chronos-2.
```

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
Registro:        scripts/registrar_S8_T2.py (experimento parte2-test-final, una ejecución por modelo: ensamble, lgbm_semillas, lgbm; tags tarea=S8-T2, ficha=35, protocolo=test jul-dic 2012 una sola vez; artefacto: predicciones). run_id: ensamble `2a2f44cc0cf04fabb0a5df2a926341e2`, lgbm_semillas `99b89a50690a4dd5adb110f49a5549a3`, lgbm `7168fcc387ea425b9597d7cb40c7ab2a`.
Reproducir:      python scripts/predecir_test_S8_T2.py (se niega a repetir si el CSV ya existe) y ejecutar notebooks/16_evaluacion_final_parte2.ipynb.
```
Revisión del PO: cifras recalculadas de forma independiente desde reports/parte2/S8-T2_predicciones_test.csv (lgbm 0.3505, lgbm_semillas 0.3468, C 0.3103; C recompuesto a partir de sus componentes coincide). Que la TCN sola dé 0.3036 en test no cambia nada: el candidato se congeló con validación (ficha 34), donde la TCN sola era 0.4031; elegirla ahora sería seleccionar con el test.

# Nota S8-T3 + S8-T4 (despliegue en Render): decisiones tomadas por el agente

No es una ficha de `reports/decisiones.md`; el PO decide si alguna pasa a ficha.

1. **Hosting.** Render (Web Service, plan free, desde `main`), por autorización del profesor. Sin cambios en modelos ni métricas.
2. **Producción.** Se queda con LightGBM (`prod/lgbm.joblib`), con respaldo `prod/lgbm_sin_lags.joblib`. `scripts/publicar_hf.py` ya lista
   ambos archivos (verificado con `--dry-run`); no se publicó nada. Subirlos es un paso del usuario (ver `docs/despliegue_render.md`). No se
   reentrenó `lgbm_semillas` para producción.
3. **Sin torch.** `requirements-render.txt` no trae torch, chronos ni xgboost (la app no usa xgboost al inferir). La app ya oculta
   GRU, TCN, Chronos-2 y el ensamble si faltan; ahora lo avisa en «Reproducir un día real» y «Próxima semana» con el texto acordado.
   `app/modelos_hf.py` tampoco descarga `dl/*.pt` cuando torch no está instalado.
4. **Arranque.** `app/app.py` usa `0.0.0.0:$PORT` solo si existe `PORT`; sin la variable el arranque local no cambia. Si la descarga de
   modelos falla (sin `HF_TOKEN`, token rechazado, sin red, carpeta no escribible) la app muestra una página de error con el motivo y lo
   escribe en el log, en vez de caerse con un traceback. El servicio queda «sano» ante Render aunque la demo esté caída: se decidió así
   para que el motivo se vea en la URL; el PO puede preferir que el proceso termine con error (cambiar `construir_demo`).
5. **Banda asimétrica del simulador.** Percentiles 10 y 90 del error firmado del total diario (`real/predicho - 1`), por día de horizonte,
   de validación (fechas <= 2012-06-30). Se regeneró `reports/app/error_horizonte_todos.csv` con `python scripts/error_horizonte.py --todos`;
   solo se agregaron dos columnas (`err_firmado_p10`, `err_firmado_p90`), las demás cifras no cambiaron. `error_horizonte.csv` (usado por
   «Próxima semana») no se tocó. La banda se aplica por hora como `prediccion * (1 + p)`, con p10 acotado a <= 0 y p90 a >= 0.
6. **Seis pestañas, no siete.** El plan habla de siete; la séptima (Asistente RAG, S7-T5) es un extra y no existe. La lista de verificación
   de la guía cubre las seis.
7. **Memoria.** Medida en Windows (conjunto de trabajo): unos 270 MB con producción y evaluación cargadas. En Linux puede variar unas
   decenas de MB; `render.yaml` fija `MALLOC_ARENA_MAX=2` para contenerla.
8. **Disco efímero.** Los modelos (unos 15 MB) se bajan en cada arranque en frío; no se usa disco persistente (no existe en el plan free).

# Nota S7-T5: asistente RAG

Decisiones de diseño para revisar (no se tocaron `decisiones.md` ni el plan):

1. **Recuperación BM25 propia, sin embeddings.** `src/rag/buscar.py` (numpy, scipy y scikit-learn; `CountVectorizer` con normalización propia:
   minúsculas, sin tildes, stopwords básicas, recorte de plurales). El título se indexa 3 veces para que pese más. Índice de 166 fragmentos,
   +1.5 MB de RAM. `sentence-transformers` (mencionado como comentario en `requirements.txt`) no se usa ni se instala en Render.
2. **Corpus versionado** en `reports/app/rag_corpus.jsonl` (166 fragmentos: 90 decisiones, 24 informe, 17 README, 35 preguntas). Hay que
   regenerarlo con `python scripts/construir_corpus_rag.py` cada vez que cambien las fichas, el informe, el README o la guía de defensa.
   Una prueba comprueba que contiene las fichas 1 a 35. Las fichas de más de 1 500 caracteres se parten por campo; las líneas de los
   campos muy largos se reparten en bloques de hasta ese tamaño. Se incluyeron además las secciones «Convenciones» y la nota S7-T4 de `decisiones.md`.
3. **Evaluación**: 28 de las 35 preguntas de defensa citan fichas (las demás citan el plan o nada). Se busca **sin** el documento de
   preguntas (si no, cada pregunta recupera su propia respuesta). Acierto@5 = 0.821 y @1 = 0.286; no se ajustó nada (umbral 70 %).
   El @1 es bajo porque muchas preguntas se contestan con dos fichas vecinas (34 y 35) o con una sección del informe que repite el contenido;
   eso no se contó como acierto. Las 5 preguntas sin acierto@5 (9, 18, 24, 32 y 33) son de redacción muy distinta a la ficha. Falta medir la
   **calidad de la redacción de Claude** (requiere la API y clave).
4. **Modo con Claude**: `claude-haiku-5-5`, `output_config={"effort": "low"}`, sistema estable con `cache_control` (el sistema es corto y quizá
   no alcance el mínimo cacheable del modelo: el caché solo ayuda si lo supera, no hace daño si no), sin temperature, top_p, top_k, thinking
   ni prefill. Texto de los bloques `type == "text"`. `refusal` cae a solo búsqueda; `max_tokens` devuelve el texto cortado con aviso.
5. **Protección de costo** en memoria (se reinicia con el servicio; con varios workers cada uno tendría su contador): 500 caracteres,
   20 por sesión de Gradio y 10 por minuto globales. Solo cuentan las llamadas a Claude; la búsqueda no tiene límite. El límite que no
   depende del código es el de gasto mensual en la Consola de Claude (paso obligatorio en `docs/despliegue_render.md`).
6. **RAM**: importar `anthropic` suma unos 80 MB de RSS la primera vez que alguien pregunta con clave puesta (import perezoso). La app local
   ronda 280 MB en Windows; en Render (512 MB) conviene vigilar *Metrics* la primera vez que se use el modo con Claude.
7. **Documentos actualizados**: informe §5, estado de la pestaña, limitaciones, README y la pregunta 32 de la guía de defensa (ya no dice
   que el asistente no se implementó). El PDF del informe (`informe/informe_parte2.pdf`, si existe) no se regeneró.
8. **Pendiente del PO**: confirmar que la pestaña extra no contradice la cifra «seis pestañas» citada en otros textos (guion de demo).

## S7-T5b: Amazon Bedrock como proveedor del asistente

1. **Cliente**: `anthropic.AnthropicBedrockMantle(aws_region=..., aws_access_key=..., aws_secret_key=...)` (SDK 2.19.0, `anthropic/lib/bedrock/_mantle.py`),
   endpoint `https://bedrock-mantle.<región>.api.aws/anthropic`, firma SigV4 con `service_name="bedrock-mantle"`. Misma llamada `messages.create`
   y mismas excepciones (`anthropic.AuthenticationError`, `PermissionDeniedError`, `RateLimitError`, `APIStatusError`, `APIConnectionError`).
   También acepta una clave de API de Bedrock: `AWS_BEARER_TOKEN_BEDROCK` (constructor `api_key=`); si coexisten claves IAM y bearer, el asistente firma con las claves IAM.
2. **Proveedor**: `ASISTENTE_PROVEEDOR` (anthropic | bedrock | ninguno) > `ANTHROPIC_API_KEY` > credenciales AWS > solo búsqueda. Modelo: `BEDROCK_MODELO`
   (por defecto `anthropic.claude-haiku-5-5`; alternativas `us.` y `global.` si pide perfil de inferencia). Región: `AWS_REGION` (por defecto `us-east-1`).
3. **Dependencia nueva**: `anthropic[bedrock]==2.19.0` (extra que trae `boto3>=1.28.57,<2` y `botocore>=1.31.57,<2`). No estaban instalados en el `.venv` (no se instalaron):
   las pruebas usan cliente simulado. El cliente se construye sin boto; boto3/botocore se importan en la primera petición firmada (primera pregunta). Con bearer token no hacen falta.
4. **Sin verificar (requiere AWS real)**: (a) la acción IAM que exige el servicio `bedrock-mantle` (la política de `docs/despliegue_render.md` incluye `bedrock-mantle:CreateInference`
   además de `bedrock:InvokeModel*`; si da AccessDenied, CloudTrail dice la acción exacta); (b) si Bedrock acepta `output_config` y `cache_control` en el system: si respondiera 400,
   el asistente no se rompe (cae a solo búsqueda con el código del error); habría que quitarlos para Bedrock; (c) el id de modelo con o sin perfil de inferencia; (d) la RAM de boto3/botocore en Render.
5. Mensaje cuando fallan las credenciales o el permiso: «las credenciales de AWS no son válidas o no tienen permiso bedrock:InvokeModel».

Revisión del PO (S7-T5, S8-T3/T4): se aceptan las notas. Producción en Render con LightGBM y respaldo lgbm_sin_lags (ficha 34); la app queda arriba mostrando el motivo si falla la descarga de modelos. El asistente queda desplegado en modo «solo búsqueda» (BM25 local, acierto@5 82 %): la API directa de Anthropic exige créditos prepagados, la cuenta de AWS no tiene acceso a Claude Haiku 5.5 en Bedrock y Haiku 4.5 no es compatible con el SDK 2.x (API 2026-10-21). El soporte de redacción (Anthropic o Bedrock) queda en el código y se activa solo con credenciales. URL: https://bike-sharing-demanda.onrender.com/

# S8-T5: verificacion de reproducibilidad desde cero

Fecha: 2026-12-10. Base: `origin/main` en b812452 (PR #34).

## Entorno
- Windows 11, Python 3.13.11 (el mismo del `.venv` principal), venv nuevo en un clon limpio de `https://github.com/Joan-Riveros/bike-sharing-ml.git` fuera del repo.
- Sin GPU. El MLflow del checkout principal se uso solo en lectura (copia de `mlflow.db`; los artefactos se leyeron de `mlruns/` sin modificarlos).

## Pasos y tiempos
| Paso | Resultado | Tiempo |
|---|---|---|
| `git clone` | correcto | 12 s |
| `python -m venv .venv` | correcto | 9 s |
| `pip install -r requirements.txt` (README tal cual) | exit 0, sin errores ni conflictos | 632 s (10.5 min) |
| `python -c "import ... ; print('ok')"` del README | `ok` | 38 s (primer import, torch/chronos) |
| `pytest -m "not slow"` | 259 passed, 1 deselected | 47 s |
| `python scripts/entrenar_evaluacion.py` | `models/lgbm_final.joblib` (1.59 MB, 13 003 filas hasta 2012-06-30) | 4 s |
| `pytest -m slow` / `pytest` completo | 1 passed / 260 passed | 15 s / 35 s |
| Notebook 16 con `nbconvert --execute` (kernel del venv) | correcto | 8 s |
| `python app/app.py` | HTTP 200 en `http://127.0.0.1:7860` a los 3 s; proceso cerrado | 3 s |

## Resultados por punto
1. Instalacion: coincide con lo que dice el README; sin pasos omitidos que bloqueen (ver observaciones).
2. Pruebas rapidas: 259 passed.
3. Cifras desde el run_id (experimento `parte2-test-final`, runs de la ficha 35):

| Modelo | Registrada (informe) | Metrica MLflow | Recalculada del artefacto MLflow | Recalculada de `reports/parte2/S8-T2_predicciones_test.csv` | Diferencia |
|---|---|---|---|---|---|
| Ensamble C (`2a2f44cc...`) | 0.3103 | 0.3103 | 0.310306 | 0.310306 | 0 a 4 decimales; predicciones identicas |
| lgbm_semillas (`99b89a50...`) | 0.3468 | 0.3468 | 0.346839 | 0.346839 | 0; identicas |
| lgbm Parte I (`7168fcc3...`) | 0.3505 | 0.3505 | 0.350455 | 0.350455 | 0; identicas |

   Las predicciones de los artefactos de MLflow y del CSV del repo coinciden elemento a elemento (`np.allclose`). RMSE/MAE/R2 del ensamble en MLflow (57.497 / 35.560 / 0.9315) coinciden con la ficha 35.
   Figura `reports/parte2/figuras/16_tabla_principal.png`: al ejecutar el notebook 16 en el clon, el PNG se regenera byte a byte identico (mismo SHA-256, `git status` limpio).
4. LightGBM de evaluacion entrenado desde el clon: RMSLE de test 0.350455 (4 376 horas) frente a 0.3505 de la Parte I y 0.3504553 de `S8-T2_metricas.json`: coincide; ademas la prueba lenta confirma que las predicciones horarias difieren menos de 1e-6 de `reports/joan/test_predicciones.csv`. No se reentreno GRU, TCN ni Chronos.
5. App: arranca sin errores (HTTP 200) con los modelos generados; se cerro y no quedan procesos.

## Problemas y observaciones
- Instalacion larga (10.5 min, torch y dependencias); no es un error, pero conviene avisarlo.
- Con otro `jupyter` global en el PATH, `python -m jupyter ...` desde el venv lanzo un shim global (error de sintaxis en `jupyter-kernelspec`) y `nbconvert` uso el kernel del Python global. Con el venv activado (Scripts primero en el PATH) usa el kernel correcto y el resultado es el mismo. No afecta a las cifras, pero es un riesgo de reproducibilidad en equipos con Python global.
- mlflow imprime un aviso `mlflow.agent.hint` por stderr al importar (inocuo; se silencia con `MLFLOW_DISABLE_AGENT_HINT=1`). En PowerShell 5.1 ese stderr se ve como `NativeCommandError` aunque el comando termine bien.
- `mlflow.db` y `mlruns/` estan en `.gitignore`: las cifras de MLflow solo se reproducen con el checkout original; en un clon limpio la verificacion se hace con `reports/parte2/S8-T2_predicciones_test.csv` (versionado).
- Las pruebas y el notebook crean en el clon `models/dl`, `models/prod`, `models/lgbm_semillas.joblib` y `models/lgbm_sin_lags.joblib` (ignorados por git); no hizo falta ejecutar `entrenar_componentes.py` para que pasaran las 260 pruebas.

## README
Ajustes hechos (solo texto): tiempos esperados y aviso de activar el entorno antes de ejecutar notebooks (seccion Entorno); como recalcular las cifras de test y regenerar las figuras 16, y que MLflow no esta en el repositorio (seccion Pruebas).

Revisión del PO (S8-T5): aceptada. Reproducción desde clon limpio sin diferencias (0.3103, 0.3468, 0.3505 a 4 decimales; figura 16 idéntica). Despliegue verificado en vivo (S8-T4).
