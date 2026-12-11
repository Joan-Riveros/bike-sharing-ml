# Guía de la demo en vivo, pestaña por pestaña

**URL:** https://bike-sharing-demanda.onrender.com/ · **Duración:** unos 5 minutos.

## Quién hace qué

| Integrante | Papel en la demo |
| :--- | :--- |
| **Jose Andres Manzaneda Manzaneda** | Maneja la app y explica las pestañas 1 a 4 |
| **Alejandro Miguel Pardo Romano** | Explica las pestañas 5 y 6 (Días parecidos y Monitoreo) y responde preguntas sobre cifras |
| **Joan Marcelo Riveros Soria** | Prepara la app antes, explica el Asistente si sobra tiempo y ejecuta el plan B si algo falla |

## Antes de empezar (Joan, 2 o 3 minutos antes)
1. Abrir la URL y esperar a que cargue: el plan gratuito se duerme y el primer arranque tarda.
2. Hacer un clic de prueba en «Reproducir» para calentar los modelos.
3. Tener el informe en PDF abierto en otra pestaña del navegador.

Arriba de la app se ven siempre tres tarjetas: 0.3103 (ensamble en test), 0.3505 (Parte I) y −11 %. Sirven de recordatorio del resultado.

## Recorrido

### 1. Reproducir un día · Jose Andres (1 min)
- **Qué hacer:** pulsar el botón «Día normal» (2012-09-19) y luego «Huracán Sandy (30-oct)».
- **Qué decir:** «En un día normal el modelo sigue la curva con sus dos picos, de mañana y de tarde. El 30 de octubre, durante Sandy, falla: no hay ningún evento parecido en los datos.»
- **Cifras:** las tarjetas sobre el gráfico muestran el RMSLE del día, el total predicho y el real. En Sandy, el ensamble predice 1.70 veces lo real y LightGBM 1.46; ese día solo hay 11 horas con registro.
- **Si preguntan por qué solo aparece LightGBM:** en el despliegue gratuito solo está LightGBM; el ensamble se evaluó en el informe (test 0.3103).

### 2. ¿Y si el clima cambia? · Jose Andres (40 s)
- **Qué hacer:** cargar «Día normal», poner lluvia en el bloque «Tarde (12-17 h)» y pulsar «Simular». Alternativa: mover el control de temperatura.
- **Qué decir:** «Cambiamos solo el clima, el historial queda igual, y la curva baja por la tarde. El efecto coincide con lo que mostró SHAP en la Parte I.»
- **Cifras:** la tarjeta de cambio total sale negativa. En test, con clima adverso, el ensamble tiene RMSLE 0.544 frente a 0.654 de la Parte I.

### 3. Próxima semana · Jose Andres (45 s)
- **Qué hacer:** dejar el lunes que viene por defecto y pulsar «Pronosticar la semana».
- **Qué decir:** «Los 7 días se encadenan: el día 2 usa la predicción del día 1, así que el error crece con el horizonte. La banda gris es el error típico, no un intervalo de confianza.»
- **Cifras:** error del total diario en validación de 0.164 el día 1, 0.183 el día 2 y entre 0.188 y 0.195 del día 3 al 7.

### 4. Simulador 2013 · Jose Andres (45 s)
- **Qué hacer:** leer el aviso de fecha simulada, elegir horizonte «7 días», aplicar una plantilla de clima y pulsar «Simular».
- **Qué decir:** «Aquí usamos el modelo de producción, entrenado con todo el dataset. Simulamos que hoy es 31/12/2012 para pronosticar 2013.»
- **Cifras:** la banda es asimétrica: el día 1 va de −3 % a +40 % del total predicho, porque en validación el modelo se quedó corto. También se compara con el mismo día de 2012.

*Jose Andres pasa la palabra a Alejandro, y sigue manejando la app.*

### 5. Días parecidos · Alejandro (40 s)
- **Qué hacer:** modo «Demanda», filtrar por 2012, elegir el 2012-09-15 y cambiar a «parecidos en condiciones».
- **Qué decir:** «El día de más demanda de todo el dataset es el sábado 15 de septiembre de 2012: despejado y de unos 25 °C. Los días parecidos sirven para explicar una predicción, no para reemplazar al modelo.»
- **Cifras:** 8 714 bicicletas ese día, 36 % de usuarios casuales. Como predictor, el método de análogos da 0.5065, peor que LightGBM sin lags (0.4562), por eso este último es el respaldo.

### 6. Monitoreo · Alejandro (45 s)
- **Qué hacer:** mostrar la regla «propuestas (calibradas)» y luego «iniciales»; señalar las alarmas y la tabla de reentrenamiento.
- **Qué decir:** «Simulamos el test día por día. La alarma de error salta si el RMSLE diario supera 0.475 durante 3 días seguidos. Sandy no la dispara porque dura menos.»
- **Cifras:** las alarmas son del 22 al 25/11, del 8 al 10/12 y del 24 al 26/12. Reentrenando cada mes, el RMSLE pasa de 0.3505 a 0.3469 (−1 %).

### 7. Asistente (solo si sobra tiempo) · Joan (30 s)
- **Qué hacer:** pulsar la pregunta de ejemplo «¿Por qué el ensamble no está en producción?».
- **Qué decir:** «Busca en la documentación del proyecto y devuelve los fragmentos relevantes, aquí la ficha 34. Acierta el fragmento correcto entre los 5 primeros en el 82 % de las preguntas de defensa. La redacción con Claude está implementada, pero necesita credenciales que no activamos.»

## Si algo falla (Joan)
- **La app no carga:** esperar uno o dos minutos; si sigue sin cargar, correr la app en local con `.venv\Scripts\python app/app.py` y abrir http://127.0.0.1:7860.
- **Si falta tiempo:** saltar las pestañas 2 y 3 y resumirlas en una frase.
- **Respaldo visual:** las figuras de `reports/parte2/figuras/` muestran lo mismo que cada pestaña.
