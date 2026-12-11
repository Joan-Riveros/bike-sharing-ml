# Guía de exposición: qué decir en cada diapositiva

**Proyecto:** Demanda horaria de bicicletas compartidas, Parte II. **Duración total:** unos 14 minutos, más preguntas.

## Reparto

| Integrante | Diapositivas | Tiempo aprox. | Rol |
| :--- | :--- | :---: | :--- |
| **Joan Marcelo Riveros Soria** | 1 a 4 y 12 | 4 min | Abre, explica el método y cierra |
| **Alejandro Miguel Pardo Romano** | 5 a 8 | 4 min | Resultados de los modelos |
| **Jose Andres Manzaneda Manzaneda** | 9 a 11 | 6 min | Despliegue, monitoreo y demo en vivo |

En la ronda de preguntas, cada uno responde sobre su bloque.

## Diapositiva por diapositiva

### 1. Portada · Joan
«Somos Joan, Alejandro y Jose Andres. En la Parte I construimos un modelo que predice la demanda horaria de bicicletas. En esta Parte II lo mejoramos y lo convertimos en un sistema que van a poder probar en vivo.»

### 2. Contexto: Parte I · Joan
«El problema es pronosticar cuántas bicicletas se piden cada hora del día siguiente en Washington, para planificar la flota. Aplicamos CRISP-DM completo, con la demanda de hace 1, 7 y 14 días como variables. El resultado fue un LightGBM con RMSLE 0.3505 en test, un 41 % mejor que la línea base. Fallaba en clima adverso, feriados y madrugada. Ese 0.3505 es nuestro punto de partida.»

### 3. CRISP-DM, segunda vuelta · Joan
«No empezamos de cero: es una segunda vuelta del mismo ciclo. El objetivo de negocio es el mismo, pero ahora el modelo tiene que ser usable. Usamos los mismos datos vistos de otras formas, probamos modelos nuevos, evaluamos con rigor y terminamos con un despliegue real.»

### 4. Protocolo · Joan
«Para que la comparación sea justa, todos los modelos pasan por el mismo protocolo. Usamos validación temporal, para que ningún modelo vea el futuro. Un cambio solo se acepta si mejora al menos 0.002 y no empeora en más de un fold. Y el test se guardó: elegimos el modelo final antes de mirarlo y lo evaluamos una sola vez.»

*Pasa la palabra a Alejandro.*

### 5. Modelado · Alejandro
«Probamos redes recurrentes (GRU), convolucionales (TCN) y Chronos-2, un modelo preentrenado de Amazon. Ninguno le ganó solo a LightGBM: Chronos-2 queda en 0.457 y la GRU en 0.419. Pero se equivocan de forma distinta. Al combinar LightGBM, Chronos-2 y la TCN, los errores se compensan y el Ensamble C es el mejor, con 0.348.»

### 6. Resultado en test · Alejandro
«En el test, que nunca habíamos tocado, el ensamble baja de 0.3505 a 0.3103: un 11 % menos de error. El intervalo de confianza de la diferencia va de −0.050 a −0.030 y no toca el cero, así que la mejora no es casualidad. Además lo reprodujimos desde cero y dio exactamente lo mismo.»

### 7. Mes a mes · Alejandro
«La mejora no depende de un mes: el ensamble gana en los seis, y en el 62 % de las horas queda más cerca de lo real. Noviembre y diciembre son los meses difíciles para los dos.»

### 8. Dónde falla · Alejandro
«Siendo honestos: los eventos sin precedente siguen fallando. En el huracán Sandy el ensamble predijo 1.7 veces lo real, porque no hay nada parecido en los datos. En clima adverso mejora, pero el error sigue alto. Navidad y los feriados también cuestan.»

*Pasa la palabra a Jose Andres.*

### 9. Despliegue · Jose Andres
«Para llevarlo a producción registramos todo en MLflow, versionamos los modelos en Hugging Face y publicamos una app en Render. Una aclaración importante: en producción va LightGBM, no el ensamble. Chronos-2 no puede pronosticar fuera del dataset y el ensamble no cabe en los 512 MB del plan gratuito. La mejora del ensamble está demostrada en el informe.»

### 10. Monitoreo · Jose Andres
«Simulamos el test día a día como si el modelo estuviera en producción. La alarma de error habría saltado tres veces, la última en Navidad. Reentrenar cada mes mejora un 1 %. El PSI se dispara cada verano por la estacionalidad, así que lo dejamos solo como dato informativo.»

### 11. Demo en vivo · Jose Andres
«Ahora pueden probarlo ustedes.» Abrir la app y seguir la **Guía de la demo** (documento aparte). Invitar al jurado a elegir una fecha.

*Al terminar la demo, vuelve a la presentación y pasa la palabra a Joan.*

### 12. Conclusiones · Joan
«En resumen, mejoramos el modelo un 11 % combinando modelos con errores distintos. Pasamos de un notebook a un sistema reproducible, monitoreado y público. Queda pendiente usar pronósticos de clima reales, mejorar los eventos raros y llevar el ensamble a producción con más memoria. Gracias, ¿preguntas?»

## Antes de empezar
- Abrir la URL de la app 2 o 3 minutos antes: el plan gratuito se duerme.
- Tener a mano el informe en PDF por si preguntan una cifra.
