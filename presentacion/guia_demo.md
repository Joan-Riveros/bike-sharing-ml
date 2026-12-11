# Guía de la demo en vivo, pestaña por pestaña

**URL:** https://bike-sharing-demanda.onrender.com/ · **Duración:** unos 7 minutos, con tres momentos en los que participa la clase.

## Quién hace qué

| Integrante | Papel en la demo |
| :--- | :--- |
| **Jose Andres Manzaneda Manzaneda** | Maneja la app, explica las pestañas 1 a 4 y conduce los momentos interactivos |
| **Alejandro Miguel Pardo Romano** | Explica las pestañas 5 y 6 (Días parecidos y Monitoreo), anota en voz alta lo que propone la clase y responde preguntas sobre cifras |
| **Joan Marcelo Riveros Soria** | Prepara la app antes, controla el tiempo, explica el Asistente si sobra tiempo y ejecuta el plan B si algo falla |

## La idea: que la clase ponga a prueba el modelo

En tres momentos la clase decide qué se le pide al modelo:
1. **Elige una fecha** real para comparar la predicción con lo que pasó.
2. **Cambia el clima** de un día y apuesta hacia dónde se mueve la curva.
3. **Inventa el clima de un día de 2013** y adivina cuántas bicicletas se pedirán antes de ver la respuesta del modelo.

**Reglas para que salga bien:**
- **Pedir una sola cosa a la vez, y concreta:** una fecha, un número o un clima, no preguntas abiertas.
- **Tomar la primera propuesta razonable.** Si nadie habla en 5 segundos, usar el valor de respaldo que indica cada momento.
- **Avisar los límites antes de que pase:** el modelo aprendió con temperaturas entre 0.8 y 41 °C. Si alguien pide 50 °C, la app lo limita a ese rango y lo avisa. Decirlo es parte de la explicación: el modelo no inventa lo que nunca vio.
- **Cada momento dura un minuto como máximo.** Joan avisa con una seña si se alarga.

## Antes de empezar (Joan, 2 o 3 minutos antes)
1. Abrir la URL y esperar a que cargue: el plan gratuito se duerme y el primer arranque puede tardar.
2. Hacer un clic de prueba en «Reproducir» para calentar los modelos.
3. Tener el informe en PDF abierto en otra pestaña del navegador.
4. Subir el zoom del navegador para que la clase lea las cifras desde lejos.

Al abrir la app, señalar la cabecera: las tres tarjetas de arriba (0.3103, 0.3505 y −11 %) recuerdan el resultado principal, y la línea «Producción: LightGBM» dice qué modelo está respondiendo en vivo.

## Recorrido

### 1. Reproducir un día · Jose Andres (1 min 30 s) · Momento interactivo 1
**Qué decir al abrir:** «Esta pestaña compara lo que el modelo predice con lo que pasó de verdad, en días que el modelo nunca vio durante su entrenamiento: el segundo semestre de 2012.»

**Primero, el ejemplo preparado:** pulsar «Día normal» (2012-09-19).
- «Esta es la curva típica de un día laboral: un pico a las 8 de la mañana, cuando la gente va al trabajo, y otro a las 5 o 6 de la tarde, cuando vuelve. La línea del modelo sigue la real casi hora por hora.»
- Señalar las tarjetas sobre el gráfico: el RMSLE del día, el total predicho y el total real, y la diferencia en porcentaje.

**Momento interactivo:** «Ahora elijan ustedes: díganme una fecha entre julio y diciembre de 2012. Puede ser su cumpleaños, un feriado o cualquier día.»
- Escribir la fecha en el campo «Fecha» (formato AAAA-MM-DD) y pulsar «Reproducir».
- Comentar lo que salga:
  - **Si acierta:** «Fíjense que acierta aunque nunca vio ese día.»
  - **Si cae en fin de semana:** «Los fines de semana no tienen los dos picos: la demanda se reparte en la tarde, porque son paseos y no viajes al trabajo.»
  - **Si cae en feriado:** «Aquí se equivoca más; los feriados son de sus puntos débiles.»
- **Respaldo si nadie propone:** 2012-12-25 (Navidad), para mostrar un día difícil.

**Para cerrar la pestaña:** pulsar «Huracán Sandy (30-oct)».
- «El 30 de octubre llegó el huracán Sandy y la ciudad se paralizó. El modelo predice un día normal de otoño y la realidad fue muchísimo menor. El ensamble predijo 1.7 veces lo real. No es un error de diseño: en dos años de datos no hay nada parecido. Además ese día solo hay 11 horas con registro.»

**Si preguntan por qué solo aparece LightGBM:** «En el despliegue gratuito solo cabe LightGBM; el ensamble se evaluó en el informe, con 0.3103 en test.» El panel plegable «Ver modelos no disponibles» explica qué falta y por qué.

### 2. ¿Y si el clima cambia? · Jose Andres (1 min 15 s) · Momento interactivo 2
**Qué decir al abrir:** «Aquí tomamos un día real y cambiamos solo el clima, dejando todo lo demás igual. Así vemos cuánto pesa el clima en la decisión de salir en bicicleta.»

**Preparación:** pulsar el ejemplo «Día normal» para cargar el día.

**Momento interactivo:** «Hagamos una apuesta. Este día estuvo despejado. ¿En qué momento del día creen que más afectaría la lluvia: en la mañana, en la tarde o en la noche?»
- Tomar la respuesta mayoritaria y poner ese bloque en «3 - Lluvia o nieve ligera». Los bloques son madrugada, mañana, tarde y noche.
- Antes de pulsar «Simular», preguntar: «¿Cuánto creen que baja el total del día: un 5 %, un 20 % o la mitad?»
- Pulsar «Simular» y mostrar la tarjeta de cambio total y la curva modificada.
- **Qué decir:** «La curva baja justo en las horas que cambiamos. El efecto coincide con lo que mostró SHAP en la Parte I: el clima es una de las variables que más mueve la predicción.»

**Variante si sobra tiempo:** «¿Y si hiciera más calor?» Mover el control «Δ temperatura» unos +8 °C y simular otra vez. En días templados, más calor suele subir la demanda, hasta cierto punto.
- **Respaldo si nadie propone:** lluvia por la tarde, o la plantilla «Lluvia por la tarde».
- **Si alguien pide un valor extremo:** la app limita la temperatura al rango de entrenamiento (0.8 a 41 °C) y lo avisa. «El modelo solo es confiable dentro de lo que vio; fuera de ese rango no lo dejamos inventar.»
- **Cifra para mencionar:** en test, con clima adverso, el ensamble tiene RMSLE 0.544 frente a 0.654 de la Parte I. Mejora, pero sigue siendo donde más se equivoca.

### 3. Próxima semana · Jose Andres (45 s)
**Qué hacer:** dejar el lunes que viene por defecto y pulsar «Pronosticar la semana».

**Qué decir:** «Ahora pronosticamos 7 días seguidos. El detalle importante es que se encadenan: para predecir el martes, el modelo usa su propia predicción del lunes como historial, porque en la realidad todavía no conoceríamos el dato real. Por eso el error crece a medida que nos alejamos.»
- Señalar las tarjetas: el error de la semana, el total predicho y el total real.
- «La banda gris es el error típico que medimos en validación, no un intervalo de confianza.»

**Cifra para mencionar:** el error del total diario es de 0.164 el día 1 y de 0.183 el día 2, y se estabiliza entre 0.188 y 0.195 del día 3 al 7. Es decir, crece al principio y luego se mantiene.

### 4. Simulador 2013 · Jose Andres (1 min 30 s) · Momento interactivo 3
**Qué decir al abrir:** «Hasta ahora usamos días que ya pasaron. Aquí vamos más allá del dataset: simulamos que hoy es 31 de diciembre de 2012 y pronosticamos días de 2013, que no existen en los datos. Para esto se usa el modelo de producción, entrenado con los dos años completos.»

Leer el aviso de fecha simulada que muestra la pantalla.

**Momento interactivo:** «Ustedes son el servicio meteorológico. Invéntenme el clima del 1 de enero de 2013.» Pedir los datos de a uno, mientras Alejandro los repite en voz alta:
- «¿Está despejado, nublado, lluvioso o con tormenta?» Va en la columna «Condición»: 1 despejado, 2 nublado, 3 lluvia o nieve ligera, 4 tormenta.
- «¿Temperatura mínima y máxima?» Recordar que es enero en Washington; lo habitual va de −5 a 10 °C.
- «¿Es feriado?» El 1 de enero sí lo es. Marcarlo hace que el modelo lo trate como tal.

Escribir esos valores en la tabla «Clima por día» (horizonte «1 día»).

**Antes de pulsar «Simular»**, hacer la apuesta: «¿Cuántas bicicletas creen que se pedirán en todo el día? Para darles una idea, un buen día de septiembre llegó a más de 8 000.» Tomar dos o tres cifras de la clase.

Pulsar «Simular» y comparar con las apuestas:
- Las tarjetas muestran el total predicho, la banda de error y el mismo día de 2012.
- «El modelo además nos dice cuánto puede equivocarse. La banda es asimétrica: el primer día va de −3 % a +40 % del total predicho, porque en validación vimos que este modelo tiende a quedarse corto. Le creemos más hacia arriba que hacia abajo.»
- «Y lo comparamos con el mismo día del año anterior, para tener una referencia.»

**Variante si sobra tiempo:** cambiar el horizonte a «7 días», aplicar la plantilla «Día templado» y simular una semana inventada.

**Respaldo si nadie propone:** plantilla «Día soleado de invierno», aplicada a todos los días.

**Si preguntan por qué aquí no está el ensamble:** «Porque Chronos-2 necesita el historial real como contexto y no puede pronosticar 2013. Además el ensamble no cabe en los 512 MB del plan gratuito.»

*Jose Andres pasa la palabra a Alejandro y sigue manejando la app.*

### 5. Días parecidos · Alejandro (45 s)
**Qué decir al abrir:** «Esta pestaña sirve para explorar los datos y para explicar las predicciones con ejemplos.»

**Qué hacer:** modo «Demanda», filtrar por 2012 y mirar el ranking de días con más demanda. Elegir el 2012-09-15 como referencia y cambiar a «parecidos en condiciones».

**Qué decir:** «El día con más demanda de todo el dataset es el sábado 15 de septiembre de 2012: despejado, unos 25 °C, fin de semana. Se pidieron 8 714 bicicletas, y el 36 % fueron usuarios casuales, mucho más que en un día laboral. Si buscamos días con condiciones parecidas, aparecen otros sábados templados y despejados. Así se le puede explicar a un usuario por qué el modelo predice lo que predice.»

**Si preguntan si los días parecidos sirven para predecir:** «Lo probamos: como predictor dan 0.5065, peor que un LightGBM sin lags, con 0.4562. Por eso sirven para explicar y no para reemplazar al modelo; el respaldo es ese LightGBM sin lags.»

### 6. Monitoreo · Alejandro (1 min)
**Qué decir al abrir:** «Esta pestaña muestra qué habría pasado si el modelo hubiera estado en producción durante el segundo semestre de 2012, día por día.»

**Qué hacer:** mostrar la regla «propuestas (calibradas)» y luego «iniciales»; señalar en el gráfico los días con alarma y la tabla de reentrenamiento.

**Qué decir:**
- «La alarma de error salta si el error diario supera 0.475 durante tres días seguidos. Habría saltado tres veces: del 22 al 25 de noviembre, del 8 al 10 de diciembre y del 24 al 26 de diciembre. Coinciden con Acción de Gracias, una racha de diciembre y Navidad.»
- «Sandy no la dispara porque la regla pide tres días seguidos, a propósito, para no reaccionar a un solo día raro.»
- «Si reentrenáramos el modelo cada mes, el error bajaría de 0.3505 a 0.3469, un 1 %. Ayuda en agosto, septiembre y octubre, pero empeora en noviembre y diciembre, porque esos meses no se parecen a lo que acaba de aprender.»
- «Las reglas "iniciales" son las que fijamos en el plan; las "propuestas" se calibraron después con los datos de validación.»

### 7. Asistente (solo si sobra tiempo) · Joan (30 s)
**Qué hacer:** pulsar la pregunta de ejemplo «¿Por qué el ensamble no está en producción?».

**Qué decir:** «Este asistente busca en toda la documentación del proyecto: el informe, las 35 fichas de decisiones y las preguntas de defensa. Devuelve los fragmentos más relevantes; aquí aparece la ficha 34, que es justamente donde se tomó esa decisión. En nuestras pruebas encuentra el fragmento correcto entre los 5 primeros en el 82 % de las preguntas. La redacción de respuestas con Claude está implementada, pero necesita credenciales que no activamos.»

**Si quedan segundos:** invitar a la clase a dictar una pregunta y escribirla. Enter también envía.

## Si algo falla (Joan)
- **La app no carga:** esperar uno o dos minutos. Si sigue sin cargar, correr la app en local con `.venv\Scripts\python app/app.py` y abrir http://127.0.0.1:7860.
- **Una propuesta de la clase da un error:** decir «el modelo no acepta ese valor, probemos con otro» y pasar al respaldo. No intentar arreglarlo en vivo.
- **Si falta tiempo:** saltar la pestaña 3 y el Asistente. Si sigue faltando, reducir el momento interactivo 2 a la plantilla «Lluvia por la tarde», sin apuesta.
- **Respaldo visual:** las figuras de `reports/parte2/figuras/` muestran lo mismo que cada pestaña.
