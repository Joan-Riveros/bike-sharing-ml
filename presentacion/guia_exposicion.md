# Guía de exposición: qué decir en cada diapositiva

**Proyecto:** Demanda horaria de bicicletas compartidas, Parte II. **Duración total:** unos 15 a 16 minutos, más preguntas.

## Reparto

| Integrante | Diapositivas | Tiempo aprox. | Rol |
| :--- | :--- | :---: | :--- |
| **Joan Marcelo Riveros Soria** | 1 a 4 y 12 | 5 min | Abre, explica el método y cierra |
| **Alejandro Miguel Pardo Romano** | 5 a 8 | 5 min | Resultados de los modelos |
| **Jose Andres Manzaneda Manzaneda** | 9 a 11 | 6 min | Despliegue, monitoreo y demo en vivo |

En la ronda de preguntas, cada uno responde sobre su bloque. Al final de cada diapositiva hay una línea **«Si preguntan»** con la respuesta corta a la duda más probable.

## Diapositiva por diapositiva

### 1. Portada · Joan
«Buenos días. Somos Joan, Alejandro y Jose Andres. En la Parte I del proyecto construimos un modelo que predice cuántas bicicletas se van a pedir cada hora en el sistema de bicicletas compartidas de Washington. En esta Parte II nos propusimos dos cosas: primero, ver si técnicas más avanzadas, como redes neuronales y modelos preentrenados, podían mejorar ese modelo; y segundo, sacarlo del notebook y convertirlo en un sistema real, con registro de experimentos, una aplicación pública y monitoreo. Al final les vamos a mostrar la aplicación en vivo para que puedan ponerla a prueba ustedes mismos.»

### 2. Contexto: Parte I · Joan
«Para entender de dónde partimos, un breve repaso. El problema es pronosticar la demanda de cada hora del día siguiente. Eso le sirve al operador para decidir cuántas bicicletas tener disponibles y cuándo redistribuirlas entre estaciones.

En la Parte I aplicamos CRISP-DM completo. Lo más importante que descubrimos es que la demanda se repite: lo que pasó ayer, hace una semana y hace dos semanas a la misma hora predice muy bien lo que va a pasar. Por eso usamos esos tres valores, que llamamos lags, como variables.

Validamos siempre respetando el tiempo, y guardamos los últimos seis meses, de julio a diciembre de 2012, como test, que evaluamos una sola vez. El resultado fue un LightGBM con un RMSLE de 0.3505, un 41 % mejor que una línea base que solo usa el promedio por hora y tipo de día. Sabíamos también dónde fallaba: con clima adverso, en feriados y de madrugada.

Ese 0.3505 es el número contra el que vamos a comparar todo lo que hicimos en esta Parte II.»

**Si preguntan por qué RMSLE:** penaliza el error relativo, así que un error de 20 bicicletas pesa más a las 4 de la mañana que en la hora pico, y no deja que las horas de mucha demanda dominen la métrica.

### 3. CRISP-DM, segunda vuelta · Joan
«CRISP-DM es un ciclo, y esta Parte II es su segunda vuelta. No empezamos de cero, retomamos cada fase.

En **negocio**, el objetivo es el mismo, pero ahora además el modelo tiene que poder usarse: necesitamos una demo, un modelo de producción y una forma de saber cuándo se degrada.

En **datos**, usamos el mismo dataset y la misma partición, pero vistos de otras formas: como secuencias para las redes neuronales, como representaciones aprendidas, los embeddings, y como días parecidos entre sí.

En **preparación** fijamos un protocolo común, que explico en la siguiente diapositiva.

En **modelado** probamos redes GRU y TCN, el modelo preentrenado Chronos-2, ensambles, embeddings y días análogos.

En **evaluación**, el candidato se congeló antes de mirar el test.

Y en **despliegue** registramos todo en MLflow, publicamos la app en Render y agregamos monitoreo y un asistente.

Alejandro y Jose Andres van a profundizar en el modelado, la evaluación y el despliegue.»

### 4. Protocolo · Joan
«Con tantos modelos, el riesgo es engañarse: probar muchas cosas y quedarse con la que tuvo suerte. Para evitarlo, fijamos tres reglas antes de empezar.

**Primera, validación temporal.** Usamos 5 cortes en el tiempo, y entre lo que el modelo aprende y lo que predice dejamos 24 horas de separación. Así ningún modelo ve información del futuro, que es exactamente la situación real.

**Segunda, una regla de adopción explícita.** Un cambio solo se acepta si mejora el error en al menos 0.002 y no empeora en más de uno de los 5 cortes. Así una mejora tiene que ser consistente, no un golpe de suerte en un solo período.

**Tercera, el test se guardó hasta el final.** Elegimos el modelo final con la validación, lo dejamos registrado, y recién entonces lo evaluamos en el test, una sola vez. Para saber si la diferencia era real, calculamos un intervalo de confianza remuestreando días, 2 000 veces.

Cada experimento quedó registrado en MLflow con su identificador, y las 35 fichas de decisiones lo citan, así que cualquier número de esta presentación se puede rastrear hasta su origen.

Alejandro les cuenta ahora qué modelos probamos y qué salió.»

**Si preguntan por qué 24 horas de separación:** porque el modelo usa lags de 24 horas o más; sin esa separación, los datos de validación se filtrarían en el entrenamiento.

### 5. Modelado · Alejandro
«Gracias, Joan. Este gráfico resume todo lo que probamos, con el error en validación; más corto es mejor.

Probamos tres familias nuevas. Una **GRU**, que es una red recurrente que lee la serie hora por hora. Una **TCN**, una red convolucional que busca patrones en ventanas de tiempo. Y **Chronos-2**, un modelo preentrenado por Amazon con millones de series de tiempo, que usamos tal cual, sin reentrenarlo con nuestros datos.

El resultado honesto es que **ninguno le ganó solo a LightGBM**: la TCN quedó en 0.403, la GRU en 0.419 y Chronos-2 en 0.457, frente a 0.373 de LightGBM. Con unos 13 000 registros horarios, un modelo de árboles bien diseñado sigue siendo muy difícil de superar.

Pero descubrimos algo importante: estos modelos **se equivocan en momentos distintos**. Chronos-2, por ejemplo, falla de madrugada, pero es igual o mejor que LightGBM desde las 5 de la tarde. Cuando dos modelos tienen errores poco relacionados, promediarlos hace que esos errores se compensen.

Por eso armamos el **Ensamble C**, que promedia LightGBM, Chronos-2 y la TCN. Llegó a 0.348, el mejor de todos, y fue el único que cumplió la regla de adopción.

También probamos representaciones aprendidas y métodos de días parecidos. No mejoraron, y lo reportamos igual: un resultado negativo también es un resultado.»

**Si preguntan por qué promediar en escala logarítmica:** porque el modelo se entrena sobre el logaritmo de la demanda; promediar ahí es coherente con la métrica y evita que una predicción muy alta domine el promedio.

### 6. Resultado en test · Alejandro
«Llegamos al momento clave: el test, los seis meses que ningún modelo había visto.

El LightGBM de la Parte I tenía 0.3505. Entrenar LightGBM con 5 semillas distintas y promediarlas lo baja a 0.3468, una mejora leve. Y el **Ensamble C llega a 0.3103**: **un 11 % menos de error**.

La pregunta natural es si esto pudo ser suerte. Para responderla calculamos el intervalo de confianza de la diferencia: va de −0.050 a −0.030. Como el intervalo completo está por debajo de cero, la mejora es estadísticamente significativa.

Además, para asegurarnos de que el resultado es reproducible, clonamos el repositorio desde cero en una máquina limpia, instalamos todo de nuevo y recalculamos las cifras: salieron exactamente iguales, hasta el cuarto decimal.»

**Si preguntan por qué no eligieron la TCN sola, que en test dio 0.3036:** porque en validación la TCN sola fue de las peores, con 0.403. Elegirla ahora sería escoger el modelo mirando el test, justo lo que el protocolo prohíbe. La decisión se tomó antes, con la validación, y la respetamos.

### 7. Mes a mes · Alejandro
«Un promedio puede esconder cosas, así que miramos el error mes por mes.

El ensamble, en azul, queda por debajo de la Parte I, en gris, en **los seis meses** del test. La mejora no viene de un mes en particular, es consistente.

Visto hora por hora, el ensamble se acerca más a la demanda real en el **62 % de las horas**. Además corrige un sesgo que tenía la Parte I: antes el modelo subestimaba la demanda en más de un 20 % en casi una de cada cuatro horas; con el ensamble, eso baja a una de cada siete.

Noviembre y diciembre son los meses más difíciles para los dos modelos: concentran feriados, el huracán Sandy y la Navidad.»

### 8. Dónde falla · Alejandro
«Y aquí queremos ser transparentes sobre lo que el modelo no resuelve.

**Huracán Sandy**, el 30 de octubre de 2012: la ciudad prácticamente se paralizó. El ensamble predijo 1.7 veces la demanda real y LightGBM 1.46. No es un error de diseño: en los dos años de datos no hay ningún evento parecido, así que ningún modelo podía aprenderlo.

**Clima adverso:** el ensamble mejora, de 0.654 a 0.544, pero sigue siendo donde más se equivoca.

**Navidad y feriados:** la demanda cambia de patrón por completo, y son justamente los días que disparan las alarmas del monitoreo.

Hay dos limitaciones de método que conviene decir: usamos el clima observado como si fuera un pronóstico, cuando en la realidad el pronóstico del clima también tendría error; y el test es una sola muestra de seis meses.

Jose Andres les explica ahora cómo llevamos todo esto a producción.»

**Si preguntan cómo se arreglaría Sandy:** con variables externas como alertas meteorológicas o cierres de la ciudad, que no están en el dataset.

### 9. Despliegue · Jose Andres
«Gracias, Alejandro. Un buen modelo en un notebook no le sirve a nadie, así que construimos el sistema completo.

**Registro:** cada experimento está en MLflow con sus parámetros, métricas e identificador.

**Versionado:** los modelos entrenados se publican en un repositorio de Hugging Face, y la aplicación los descarga al arrancar.

**Aplicación:** está hecha con Gradio y publicada en Render, en el plan gratuito.

**Respaldo:** si faltan datos recientes, la app cambia automáticamente a un LightGBM que no necesita lags.

Ahora, una decisión importante: **en producción va LightGBM, no el ensamble**. Hay dos razones técnicas. La primera es que Chronos-2 necesita el historial real del dataset como contexto, así que no puede pronosticar fechas posteriores, como 2013. La segunda es la memoria: el plan gratuito tiene 512 MB, la app con LightGBM ya usa unos 270, y el ensamble, con PyTorch y Chronos-2, no cabe.

Por eso separamos dos conceptos: el **modelo de evaluación**, el ensamble, que demuestra que la mejora es posible, y el **modelo de producción**, LightGBM, que es el que se puede operar hoy con estos recursos.»

**Si preguntan si entonces la mejora no sirve:** sirve y está demostrada; con un servidor de más memoria el ensamble se podría desplegar sin cambiar nada del protocolo.

### 10. Monitoreo · Jose Andres
«Un modelo en producción se degrada con el tiempo, así que diseñamos cómo vigilarlo. Para probarlo, simulamos los seis meses del test día por día, como si el modelo estuviera operando de verdad.

Definimos una **alarma de error**: salta si el error diario supera 0.475 durante tres días seguidos. En el test habría saltado **tres veces**: a fines de noviembre, a principios de diciembre y en Navidad. Son justamente los períodos atípicos que mostró Alejandro.

Probamos también una **política de reentrenamiento mensual**: reentrenar cada mes con los datos nuevos baja el error de 0.3505 a 0.3469, un 1 %. Ayuda de agosto a octubre, pero en noviembre y diciembre empeora, porque esos meses no se parecen a lo que acaba de aprender.

Y medimos el **PSI**, un índice que compara la distribución de los datos nuevos con la de entrenamiento. Se dispara todo el verano, pero solo por la estacionalidad normal, no por un problema real. Por eso lo dejamos como dato informativo y no como alarma: habría dado falsas alarmas constantemente.»

**Si preguntan por qué Sandy no dispara la alarma:** porque la regla exige tres días seguidos de error alto, y Sandy afectó uno o dos días. Es una decisión consciente para no alarmarse por un solo día raro.

### 11. Demo en vivo · Jose Andres
«Ahora pueden comprobarlo ustedes. La aplicación está publicada en esta dirección y cualquiera puede abrirla.»

Abrir la app y seguir la **Guía de la demo** (documento aparte). Antes de empezar, invitar al jurado: «Si quieren, elijan una fecha del segundo semestre de 2012 y vemos qué predice el modelo frente a lo que pasó.»

*Al terminar la demo, vuelve a la presentación y pasa la palabra a Joan.*

### 12. Conclusiones · Joan
«Para cerrar, tres ideas.

**Primero, se mejoró el modelo.** El ensamble bajó el error de test de 0.3505 a 0.3103, un 11 % menos, con una diferencia estadísticamente significativa. La lección más interesante es que la mejora no vino de un modelo más complejo, sino de combinar modelos que se equivocan de forma distinta.

**Segundo, ya no es un notebook, es un sistema.** Tiene experimentos rastreables, modelos versionados, una aplicación pública, monitoreo con una política de reentrenamiento y se reproduce desde cero con los mismos resultados.

**Tercero, sabemos qué falta.** Usar pronósticos de clima reales en lugar del clima observado, incorporar información externa para eventos raros como Sandy o los feriados, y desplegar el ensamble cuando haya un servidor con más memoria.

Muchas gracias. Quedamos atentos a sus preguntas.»

## Antes de empezar
- Abrir la URL de la app 2 o 3 minutos antes: el plan gratuito se duerme.
- Tener a mano el informe en PDF por si preguntan una cifra.
- Ensayar los cambios de turno entre integrantes: cada uno cierra su bloque presentando al siguiente.
