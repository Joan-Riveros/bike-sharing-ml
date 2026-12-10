# Guion de la demo de 5 minutos (Parte II)

Basado en el guion del plan ([`plan_sprints_parte2.md`](plan_sprints_parte2.md) §6) y en las siete pestañas que la app tiene hoy (`app/app.py`): seis con modelos y el «Asistente» (RAG), que se muestra solo si sobra tiempo. Las cifras salen de las fichas de [`reports/decisiones.md`](../reports/decisiones.md); si una cifra de la pantalla difiere de la del guion, vale la de la pantalla (se calcula en vivo con el mismo modelo) y se avisa.

**URL de la demo:** <https://bike-sharing-demanda.onrender.com/> (Render; ver [`despliegue_render.md`](despliegue_render.md)). Si no responde, la demo se corre en local (plan B abajo).

## Antes de empezar (2 minutos de preparación, no cuentan en los 5)

1. Abrir la URL de la demo 2 a 3 minutos antes: el plan gratuito se duerme tras un rato de inactividad y el primer arranque tarda. Hacer un clic de prueba en «Reproducir» para calentar los modelos.
2. Tener abierta una segunda pestaña del navegador con el informe (`informe/informe_parte2.pdf`) en la tabla principal, por si preguntan una cifra.
3. Orden de pestañas en pantalla: Reproducir un día real, Próxima semana, Simulador: después del dataset, ¿Y si el clima cambia?, Monitoreo, Días parecidos. El guion las recorre en un orden pensado para contar una historia (de lo real a lo simulado a lo operado); ir cambiando de pestaña con un clic.

## Guion por pestaña

| Tiempo | Pestaña | Qué hacer (clics) | Qué decir | Cifra a mostrar |
| :---: | :--- | :--- | :--- | :--- |
| 0:00-0:30 | (portada de la app) | Mostrar el título y señalar las pestañas. | «Es el sistema integrado: un servicio de inferencia (`servicio.py`), modelos de evaluación y de producción, y precálculos de monitoreo. La demanda es el total de la ciudad en 2011-2012.» | Ninguna. Decir una frase del resultado: ensamble 0.3103 frente a 0.3505 de la Parte I en test. |
| 0:30-1:30 | **1. Reproducir un día real** | Pulsar el ejemplo «Día normal» (2012-09-19) y luego «Huracán Sandy (30-oct)» (2012-10-30). Marcar las casillas «Ensamble» y «TCN» si aparecen. | «En un día normal el modelo sigue la curva con sus dos picos. El 30 de octubre, durante Sandy, falla y es un resultado que mostramos: el evento no tiene precedente en los datos, y el ensamble no lo mitiga.» | Sandy: el ensamble C predice 1.70 veces lo real y LightGBM 1.46 (solo 11 horas con registro); Chronos-2 solo, 3.12 (ficha 35). Mostrar el RMSLE y el total que muestra la pantalla. |
| 1:30-2:00 | **2. ¿Y si el clima cambia?** | Cargar el día «Día normal», cambiar el bloque «Tarde (12-17 h)» a lluvia (weathersit 3) y pulsar «Simular». Alternativa: mover el slider de temperatura. | «Cambiamos solo el clima y el historial es el mismo: la curva baja por la tarde. El efecto coincide con lo que mostró SHAP en la Parte I. Los valores se limitan al rango de entrenamiento: 0.8 a 41 °C.» | El delta total y por hora que muestra la pantalla. Decir que en test, con clima adverso, el RMSLE del ensamble es 0.544 frente a 0.654 de la Parte I (ficha 35). |
| 2:00-2:45 | **3. Próxima semana** | Elegir un lunes del test (por ejemplo el que viene por defecto) y pulsar «Pronosticar la semana»; cambiar el selector de modelo entre LightGBM y, si aparece, el ensamble. | «Los 7 días se encadenan: el día 2 usa como historial la predicción del día 1, así que el error crece con el horizonte. La banda es el error típico, no un intervalo de confianza.» | Error del total diario por horizonte en validación: 0.164 el día 1, 0.183 el día 2 y entre 0.188 y 0.195 del día 3 al 7; sesgo cerca de −11 % (`error_horizonte_todos.csv`). |
| 2:45-3:30 | **4. Simulador: después del dataset** | Leer el aviso de fecha simulada. Elegir horizonte «7 días», aplicar la plantilla «Día templado» o «Día soleado de invierno» y pulsar «Simular». Mostrar la comparación con el mismo día de 2012. | «Aquí usa el modelo de producción, entrenado con todo el dataset. El aviso dice: “Estamos simulando que hoy es 31/12/2012 para tener datos en los cuales basarnos”. Los últimos 14 días del historial son fiestas de fin de año, con demanda baja.» | La banda por día (asimétrica: el día 1 va de −3 % a +40 % del total predicho, porque en validación el modelo se quedó corto) y la comparación 01/01/2013 frente a 03/01/2012. Decir que producción es LightGBM, no el ensamble, y por qué: Chronos-2 necesita el contexto del dataset y no pronostica 2013; el ensamble no cabe en 512 MB (ficha 34). |
| 3:30-4:15 | **5. Días parecidos** | Con el modo «Demanda», filtrar por año 2012 y mirar el ranking de más demanda. Elegir el día 2012-09-15 como referencia y cambiar a «parecidos en condiciones». | «Es un explorador descriptivo. El día de más demanda de 2012 y de todo el dataset es el 15 de septiembre: un sábado despejado de unos 25 °C. Los parecidos en condiciones son los análogos de la ficha 32; sirven para explicar, no como respaldo.» | 2012-09-15: 8 714 bicicletas, 36 % de casuales (`reports/app/dias.csv`). Análogos: calendario 0.5065 frente a 0.4562 del LightGBM sin lags, por eso el respaldo es LightGBM sin lags (ficha 32). |
| 4:15-5:00 | **6. Monitoreo** | Mostrar la regla «propuestas (calibradas)» y luego «iniciales»; señalar los eventos de alarma y la tabla de reentrenamiento mensual. | «Es una simulación del test día por día. La alarma de error (RMSLE diario > 0.475 durante 3 días) habría saltado tres veces, la última en Navidad. Sandy no la dispara porque exige 3 días. El PSI frente a train está alto casi todo el verano por estacionalidad, así que es solo informativo.» | Alarmas: 22-25/11, 8-10/12 y 24-26/12. Reentrenar cada mes: RMSLE global 0.3505 a 0.3469 (−1.0 %), mejora de agosto a octubre y empeora en nov-dic (ficha 33). |
| 5:00 | Cierre | Volver a la portada. | «Limitaciones: clima observado como pronóstico, una sola muestra de seis meses, Navidad, feriados y Sandy fallan, y el ensamble no está desplegado. El informe y las fichas tienen el detalle y los `run_id`.» | Si sobra tiempo: 0.3103 [IC95 de la diferencia −0.0502, −0.0304]. |

## Si algo se sale del guion

- **Si falta tiempo**, saltar la pestaña 2 (queda en la pestaña 1 con el ejemplo de Sandy) y la 3 (se resume en una frase sobre el error por horizonte).
- **Si preguntan por el asistente RAG (o sobra tiempo):** pestaña «Asistente», preguntar «¿Por qué el ensamble no está en producción?». Pulsar el botón «Preguntar» (Enter no envía). En la demo funciona en modo «solo búsqueda»: devuelve la pregunta 7 de defensa y la ficha 34. La redacción con Claude queda preparada pero no activa (la cuenta de AWS no tiene acceso a Haiku 5.5, y Haiku 4.5 no es compatible con la versión del SDK). Recuperación: acierto@5 de 82 % en las preguntas de defensa.
- **Si el ensamble no aparece en las casillas de la pestaña 1 o en el selector de la pestaña 3:** es normal; sus archivos (`models/dl/tcn.pt`, etc.) solo existen en la máquina de desarrollo y no caben en el hosting gratuito. Mostrar las cifras del informe (sección 2 y 10).
- Las preguntas probables están en [`preguntas_defensa_parte2.md`](preguntas_defensa_parte2.md).

## Plan B si la app gratuita está dormida o sin conexión

1. **Despertarla primero.** Abrir la URL y esperar el arranque (puede tardar de uno a varios minutos en un plan gratuito); no empezar la exposición con la app todavía cargando.
2. **Ejecución local.** Desde la raíz del repositorio y con el entorno activado (los modelos deben existir en `models/`; se generan con `python scripts/entrenar_evaluacion.py` y `python scripts/entrenar_produccion.py`; el ensamble además pide `python scripts/entrenar_componentes.py`):

   ```bash
   .venv\Scripts\activate
   python app/app.py        # abre http://127.0.0.1:7860
   ```

   En local, las pestañas 1 y 3 sí ofrecen GRU, TCN, Chronos-2 y ensamble (Chronos-2 se descarga una vez, ~456 MB, así que conviene haber corrido la app con conexión antes).
3. **Capturas y figuras de respaldo.** El repositorio no incluye capturas de la app. Recomendación: tomar una captura de cada pestaña con los ejemplos de arriba el día antes y guardarlas fuera de Git. Mientras tanto, las figuras de [`reports/parte2/figuras/`](../reports/parte2/figuras/) sirven como respaldo visual de lo mismo: `16_sandy.png` (pestaña 1), `11_error_por_hora.png` y `16_errores_hora_tipo_clima.png` (pestaña 1/2), `14_ejemplos_analogos.png` (pestaña 5), `15_eventos_alarma.png`, `15_psi.png` y `15_reentrenamiento.png` (pestaña 6) y `16_tabla_principal.png` (resultado).
4. **Última salvaguarda.** El [informe de la Parte II](../informe/informe_parte2.md) y las fichas 33 a 35 contienen todas las cifras mostradas en el guion.
