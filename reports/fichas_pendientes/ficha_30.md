## Ficha 30 — Ensamble final de validación (borrador S6-T5; el PO la incorpora a `reports/decisiones.md`)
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
Registro MLflow: pendiente; el PO ejecuta scripts/registrar_S6_T5.py (run del ensamble, tags tarea=S6-T5, ficha=30).

