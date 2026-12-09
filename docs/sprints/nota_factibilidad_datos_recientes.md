# Nota de factibilidad S5-T8: datos recientes de Capital Bikeshare y Open-Meteo

Tarea extra y exploratoria (tope de 2 horas). No se integra nada. Script reproducible: `scripts/descargar_datos_recientes.py --mes 2026-11` (todo se guarda en `%TEMP%\bike_recent`, nada en el repositorio).

## Recomendación (en simple)

**No incluir los datos recientes en el alcance como una pieza de predicción.** Descargar y preparar los datos sí es fácil (menos de 5 minutos). Lo que falla es que el sistema hoy es unas 3,4 veces más grande que en 2012, y el modelo no sabe esa escala: predice cerca de un tercio de lo real. Para usarlo habría que reentrenar con datos nuevos, y eso ya es otro proyecto. Lo que sí vale la pena es mostrarlo como **hallazgo de deriva** en la pestaña de monitoreo (S7-T3): «el mismo modelo, con datos de 2026, se equivoca así». Eso refuerza el punto de MLOps sin costo de mantenimiento.

## 1. Viajes por hora: sí se puede

- Fuente: `https://s3.amazonaws.com/capitalbikeshare-data/AAAAMM-capitalbikeshare-tripdata.zip` (un zip por mes). El listado público del bucket quedó congelado en 2024-11, pero los archivos posteriores existen: el último disponible hoy (9-dic-2026) es **2026-11** (26,8 MB zip; 103 MB de CSV); 2026-12 responde 404.
- Formato nuevo (no es el de 2012): `ride_id, rideable_type, started_at, ended_at, start_station_name/id, end_station_name/id, start_lat, start_lng, end_lat, end_lng, member_casual`. Ya no hay `cnt`, ni `casual/registered` (hay `member_casual`), y hay bicicletas clásicas y eléctricas.
- Agregación: se cuenta cada viaje en la hora de **inicio** (`started_at` redondeado hacia abajo a la hora; son horas locales de Washington, America/New_York, sin zona en el archivo) y se rellenan con 0 las horas sin viajes. Esa definición coincide con la de `hour.csv`.
- Resultado: **515.109 viajes en 720 horas** (noviembre 2026), sin horas faltantes; con octubre (677.607 viajes) para los lags: 1.392 horas.

## 2. Clima de Open-Meteo: sí se puede

`archive-api.open-meteo.com/v1/archive` (lat 38.9072, lon -77.0369, `timezone=America/New_York`, km/h y °C) devolvió las 1.392 horas sin vacíos. Mapeo al esquema de `predict.py`: `temperature_2m` a `temp_c`, `apparent_temperature` a `atemp_c`, `relative_humidity_2m` a `hum_pct`, `wind_speed_10m` a `windspeed_kmh`, `hr` de la hora local y `weather_code` (WMO) a `weathersit`:

| weathersit | Descripción del Readme | Códigos WMO |
|---|---|---|
| 1 | Despejado, pocas nubes, parcialmente nublado | 0, 1, 2 |
| 2 | Neblina + nublado | 3 (cubierto), 45, 48 (niebla) |
| 3 | Nieve o lluvia ligera, lluvia ligera con tormenta | 51, 53, 55, 56, 57 (llovizna), 61, 63, 71, 73, 77, 80, 81, 85, 95 |
| 4 | Lluvia fuerte, hielo, tormenta fuerte, nieve + niebla | 65, 66, 67, 75, 82, 86, 96, 99 |

Justificación: el Readme define 1 a 4 por nubosidad, neblina y precipitación ligera o fuerte; WMO separa la intensidad de forma parecida. Es una convención nuestra (el dato original venía de otra fuente), así que el mapeo es aproximado, sobre todo 3 contra 4. Noviembre 2026 queda en 423 h tipo 1, 217 h tipo 2, 77 h tipo 3 y 3 h tipo 4; noviembre 2012 tenía 488, 205, 27 y 0, una distribución parecida. Rangos: 0,9 a 30,5 °C y viento hasta 36,7 km/h, dentro de los límites de `validar_pronostico`.

## 3. Escala

Demanda media diaria: **17.170 viajes/día en nov-2026 contra 5.089 en nov-2012: ratio 3,37**. En octubre el ratio es 3,07 (19.663 contra 6.414). Mucho del aumento es estructural (flota eléctrica, más estaciones, y un conteo que ahora incluye viajes sin estación), no climático.

## 4. Prueba rápida con el modelo de producción

Modelo `lgbm` de producción, un día a la vez (horizonte día siguiente) con lags reales de 2026 y clima de Open-Meteo; 7 días por semana, Veterans Day (11-nov) como feriado. Como referencia, el RMSLE típico en 2012 es 0,39 a 0,44.

| Semana | RMSLE sin reescalar | Sesgo | RMSLE reescalado | Sesgo reescalado |
|---|---|---|---|---|
| 2 a 8 nov | 1,03 | -64,2 % | 0,45 | +15,6 % |
| 9 a 15 nov | 1,02 | -64,1 % | 0,46 | +21,1 % |
| 16 a 22 nov | 0,93 | -60,3 % | 0,41 | +29,9 % |

Falla como se esperaba: el modelo predice solo cerca del **36-40 % de lo real** (RMSLE más del doble que en 2012). Reescalado simple (multiplicar por la media de los 28 días previos de 2026 sobre la del mismo periodo de 2012, factor 3,2 a 3,4), solo diagnóstico: el RMSLE baja a 0,41-0,46 (casi el nivel de 2012), pero sobrecorrige (+16 a +30 %), porque los lags reales ya suben algo la predicción; la escala óptima sería 2,5 a 2,8. Conclusión: la forma horaria sí se conserva (por eso el RMSLE vuelve a 0,4), lo que falla es el nivel. No se adopta el reescalado.

## 5. Riesgos

- **Descarga:** 27 a 33 MB por mes (103 MB descomprimido); un par de meses cabe sin problema. No se debe guardar en el repo ni en el Space de Hugging Face.
- **URLs:** el patrón `AAAAMM-capitalbikeshare-tripdata.zip` se mantiene, pero el listado público del bucket está desactualizado (2024-11) y el esquema de columnas ya cambió una vez (2020). Open-Meteo es gratuito y sin clave, con límites de uso y un retraso de unos 5 días en el archivo.
- **Licencia:** la web de Capital Bikeshare (`capitalbikeshare.com/data-license-agreement`) da una licencia no exclusiva, libre de regalías, para «access, reproduce, analyze, copy, modify, distribute in your product or service» para cualquier fin lícito, pero **prohíbe alojar o publicar los datos como conjunto autónomo** (se permite incluirlos como material fuente en análisis o informes no comerciales), prohíbe usar sus marcas o sugerir respaldo, e intentar correlacionar con personas. Por tanto: no subir los CSV al repo ni al Space; publicar solo agregados por hora y citar la fuente. Open-Meteo pide atribución (CC BY 4.0 para los datos).
- **Mantenimiento:** estimado de 1 a 2 días de trabajo para una integración mínima y luego cada cambio de esquema o corte de datos rompe el pipeline. Una demo con datos de «ayer» exigiría además un pronóstico, no solo clima observado.

## Si se decidiera incluirlo (no recomendado ahora)

Implicaría: (1) reentrenar o recalibrar con 2013-2026 o con un ajuste de nivel validado en el tiempo, con ficha de decisión y MLflow; (2) una tarea de ingesta con pruebas y versión fija de los datos; (3) rehacer los contratos de `servicio.py` y de la app, que hoy asumen 2011-2012; (4) revisar la licencia antes de publicar. Cada una es de tamaño M o mayor y quedaría fuera del tiempo previsto para los Sprints 5 a 8.
