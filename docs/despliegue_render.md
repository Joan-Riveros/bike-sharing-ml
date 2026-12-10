# Despliegue de la demo en Render (S8-T4)

Guía paso a paso para publicar la app Gradio en Render. Hugging Face exige PRO para los Spaces Gradio y el profesor autorizó
desplegar en otro servicio. Esta guía no contiene credenciales: el token se escribe solo en el panel de Render.

## Qué se despliega

| Elemento | Valor |
| :--- | :--- |
| Servicio | Web Service de Python, plan **Free** (unos 512 MB de RAM, se duerme tras unos 15 minutos sin visitas) |
| Rama | `main` del repositorio de GitHub |
| Build | `pip install --upgrade pip && pip install -r requirements-render.txt` |
| Arranque | `python app/app.py` (escucha en `0.0.0.0` y en el puerto de la variable `PORT` que pone Render) |
| Modelos | Se descargan al arrancar del model repo privado `JoanRiveros/bike-sharing-demand-modelos` con `HF_TOKEN` |
| Modelo en producción | LightGBM (`prod/lgbm.joblib`) con respaldo `prod/lgbm_sin_lags.joblib` (ficha 34) |
| Sin torch | No se instalan `torch` ni `chronos`: GRU, TCN, Chronos-2 y el ensamble no se ofrecen y la app lo avisa |

Memoria medida con el entorno mínimo (Windows, conjunto de trabajo del proceso): unos 240 MB con la app armada, 254 MB tras pronosticar
7 días en el simulador y unos 270 MB con el servidor atendiendo además «Reproducir un día real» y «Próxima semana». Queda un margen de
más de 240 MB bajo el límite de 512 MB.

## Antes de empezar (pasos suyos)

1. **Modelos en Hugging Face.** El model repo debe tener `models/prod/lgbm.joblib` y `models/prod/lgbm_sin_lags.joblib`
   (más `lgbm_final.joblib`, que la app también necesita). Si falta alguno, publíquelos desde su computador (ya con `hf auth login`):

   ```bash
   python scripts/publicar_hf.py modelos --dry-run     # revisa la lista, no se conecta
   python scripts/publicar_hf.py modelos               # sube lo que falta al model repo (privado)
   ```

   `prod/lgbm_sin_lags.joblib` ya está en la lista del script. No hace falta reentrenar nada: producción se queda con LightGBM tal cual.
2. **Token de lectura.** En Hugging Face: *Settings > Access Tokens > Create new token > Read*. Guárdelo; lo pegará en Render
   (paso 4). No lo escriba en el repositorio, en `render.yaml` ni en el chat.
3. **Código en GitHub.** La rama `main` debe contener `render.yaml`, `requirements-render.txt` y `app/` (es decir, haber hecho merge
   de la rama `parte2/S8-T4-render`).

## Activar el asistente con Claude (opcional)

La pestaña «Asistente» busca en la documentación del proyecto (índice local, sin costo). Si además quiere que **Claude Haiku 5.5**
redacte la respuesta a partir de los fragmentos encontrados, haga lo siguiente. **Sin la clave el asistente funciona igual, en modo
«solo búsqueda»** (muestra los fragmentos con su fuente); nunca se cae.

1. Entre a la Consola de Claude (<https://console.anthropic.com>) y cree una clave: *Settings > API Keys > Create Key*. Cópiela una sola vez.
2. **Fije un límite de gasto mensual** en la misma Consola (*Settings > Limits*, o *Billing* según la versión del panel) antes de pegar
   la clave: la URL de Render es pública y cualquiera puede preguntar. La app ya limita la pregunta a 500 caracteres, 20 preguntas por
   sesión y 10 por minuto en todo el servicio, pero el límite de la Consola es la protección que no depende del código.
3. En Render, en *Environment*, agregue `ANTHROPIC_API_KEY` con esa clave (con el Blueprint, Render la pide al aplicar porque está declarada
   sin valor, `sync: false`). Guarde y reinicie el servicio. No la escriba en el repositorio, en `render.yaml` ni en el chat.
4. Compruebe en la pestaña «Asistente» que el indicador diga «con Claude Haiku 5.5». Si dice «solo búsqueda» con el aviso de que la
   clave no es válida, vuelva a crearla; si dice que no hay clave, revise el nombre de la variable.

## Crear el servicio

### Opción A: desde el Blueprint (recomendada)

1. En <https://dashboard.render.com> elija **New > Blueprint** y conecte el repositorio de GitHub del proyecto.
2. Render lee `render.yaml` y propone el servicio `bike-sharing-demanda` (plan Free, rama `main`).
3. Render pide el valor de `HF_TOKEN` (está declarada sin valor, `sync: false`): pegue el token de **lectura** del paso 2.
4. Pulse **Apply**. Comienza el primer despliegue.

### Opción B: manual

1. **New > Web Service**, conecte el repositorio, rama `main`, *Runtime*: Python 3.
2. *Build Command*: `pip install --upgrade pip && pip install -r requirements-render.txt`
3. *Start Command*: `python app/app.py`
4. *Instance Type*: **Free**. *Health Check Path* (Advanced): `/`.
5. *Environment*: agregue
   - `HF_TOKEN` = el token de **lectura** de Hugging Face;
   - `PYTHON_VERSION` = `3.13.11` (el mismo del proyecto);
   - opcionales: `GRADIO_ANALYTICS_ENABLED` = `False` y `MALLOC_ARENA_MAX` = `2` (menos memoria en Linux).
6. **Create Web Service**.

## Qué esperar en el primer arranque

- **Build (3 a 8 minutos aproximadamente):** instala numpy, pandas, scikit-learn, LightGBM, matplotlib, Gradio y `huggingface_hub`. Sin
  torch es mucho más corto que con `requirements.txt`.
- **Primer arranque (1 a 2 minutos más):** la app descarga unos 15 MB de modelos del model repo a `models/` (carpeta escribible del
  proyecto; el disco de Render es efímero, así que en cada despliegue o reinicio se vuelve a descargar) y arma las pestañas. El log dice
  `Your service is live` cuando Render ve `/` respondiendo.
- **Plan Free:** tras unos 15 minutos sin visitas el servicio **se duerme**. La primera visita siguiente tarda en despertarlo
  (de 30 segundos a un minuto o más, porque vuelve a descargar los modelos). Abra la URL unos minutos antes de la demo y no la cierre.
- **Si falta o está mal `HF_TOKEN`:** la app no se cae sin explicar: la URL muestra «La demo no pudo arrancar» con el motivo (falta
  `HF_TOKEN`, el token fue rechazado o falló la red) y el mismo texto queda en el log. Corrija la variable en *Environment* y pulse
  **Manual Deploy > Restart service**.

## Cómo ver los logs

En el panel del servicio, pestaña **Logs**: allí salen el build, la descarga de modelos y los errores (busque `ERROR al preparar los
modelos`). **Events** muestra cada despliegue y reinicio. **Metrics** muestra la memoria (debe quedar en torno a 300 MB).

## Lista de verificación de la demo (plan §6) en la URL pública

La URL tiene la forma `https://bike-sharing-demanda.onrender.com` (Render muestra la suya arriba del servicio). La app tiene seis
pestañas; la séptima del plan (Asistente RAG) es un extra que no se construyó.

- [ ] La URL abre, sin error, y se ven las seis pestañas. No aparece «La demo no pudo arrancar».
- [ ] **1. Reproducir un día real:** elegir «Huracán Sandy (30-oct)». Aparece la curva del modelo contra lo real y el aviso de horas sin
      registro; el modelo falla ese día y se explica. Aparece el aviso «En el despliegue gratuito solo está LightGBM; el ensamble se
      evaluó en el informe (test 0.3103)» y las casillas GRU, TCN, Chronos-2 y Ensamble no se ofrecen.
- [ ] **2. Próxima semana:** elegir un lunes y pronosticar. Se ven las 168 horas, la tabla por día y la banda de error; el selector de
      modelo ofrece `lgbm` (y `lgbm_semillas`), con el mismo aviso.
- [ ] **3. Simulador: después del dataset:** con 1 día y luego con 7 días, ver el aviso «Estamos simulando que hoy es 31/12/2012…», el
      aviso de fiestas, la banda (sube más de lo que baja) y la comparación con el mismo día de 2012.
- [ ] **4. ¿Y si el clima cambia?:** tomar un día soleado, poner lluvia por la tarde y ver que la curva modificada cae; el delta total es
      negativo.
- [ ] **5. Monitoreo:** se ven las alarmas del test y el efecto del reentrenamiento mensual.
- [ ] **6. Días parecidos:** el día de más demanda de 2012 y sus parecidos; diferencia de clima y de % de casuales.
- [ ] **Tiempos:** cada acción responde en pocos segundos con el servicio despierto. La memoria en *Metrics* no pasa de unos 350 MB.
- [ ] **Dormido y despierto:** esperar a que se duerma (o reiniciarlo con *Manual Deploy > Restart service*) y comprobar que la primera
      visita vuelve a cargar todo sin errores.

## Si algo falla

| Síntoma | Causa probable | Qué hacer |
| :--- | :--- | :--- |
| Página «La demo no pudo arrancar», menciona `HF_TOKEN` | La variable no está o el token es inválido | *Environment*: pegar un token de lectura nuevo; reiniciar |
| Página de error, «Hugging Face rechazó el token» | El token no tiene permiso sobre el model repo | Crear el token con la misma cuenta dueña del repo |
| Página de error, «No se pudo descargar prod/lgbm.joblib» | El archivo no está en el model repo | Ejecutar `python scripts/publicar_hf.py modelos` |
| El build falla instalando | Versión de Python distinta | Revisar que `PYTHON_VERSION` sea `3.13.11` |
| El servicio se reinicia solo y el log dice `Out of memory` | Se superó 512 MB | Revisar *Metrics*; abrir menos pestañas a la vez; avisar al equipo |
