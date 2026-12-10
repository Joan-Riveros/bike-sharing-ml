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
