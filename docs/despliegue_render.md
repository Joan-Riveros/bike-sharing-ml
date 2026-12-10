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

## Asistente con Amazon Bedrock

Alternativa a la API directa de Anthropic: la misma redacción con **Claude Haiku 5.5**, pero facturada con sus créditos de AWS. El
asistente elige el proveedor así: `ASISTENTE_PROVEEDOR` (`anthropic`, `bedrock` o `ninguno`) si existe; si no, `anthropic` cuando hay
`ANTHROPIC_API_KEY`; si no, `bedrock` cuando hay `AWS_ACCESS_KEY_ID` y `AWS_SECRET_ACCESS_KEY`; si no, «solo búsqueda». Para usar solo
Bedrock, no defina `ANTHROPIC_API_KEY`. El cliente es `AnthropicBedrockMantle` del SDK (`anthropic/lib/bedrock/_mantle.py`), que firma las
peticiones con SigV4 contra `https://bedrock-mantle.<región>.api.aws/anthropic`.

1. **Usuario IAM solo para la demo.** En la consola de AWS: *IAM > Users > Create user*, sin marcar «Provide user access to the AWS
   Management Console» (sin acceso a la consola). No le asigne políticas administradas. En *Permissions > Add permissions > Create
   inline policy > JSON* pegue una política de mínimo privilegio como esta (región `us-east-1`; cambie `ACCOUNT_ID` por su número de
   cuenta de 12 dígitos):

   ```json
   {
     "Version": "2012-10-17",
     "Statement": [
       {
         "Sid": "InvocarHaiku55",
         "Effect": "Allow",
         "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
         "Resource": [
           "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-haiku-5-5",
           "arn:aws:bedrock:us-east-1:ACCOUNT_ID:inference-profile/us.anthropic.claude-haiku-5-5",
           "arn:aws:bedrock:us-east-1:ACCOUNT_ID:inference-profile/global.anthropic.claude-haiku-5-5",
           "arn:aws:bedrock:*::foundation-model/anthropic.claude-haiku-5-5"
         ]
       },
       {
         "Sid": "InvocarPorMantle",
         "Effect": "Allow",
         "Action": "bedrock-mantle:CreateInference",
         "Resource": "*"
       }
     ]
   }
   ```

   El comodín de región (`arn:aws:bedrock:*::foundation-model/...`, último recurso del primer bloque) cubre el modelo base en las regiones a las que un perfil de inferencia
   entre regiones (Geo o Global) puede enrutar la petición. **Importante:** el SDK no usa la acción clásica `bedrock:InvokeModel`
   sino el servicio `bedrock-mantle` (el código firma con `service_name="bedrock-mantle"`, en `_mantle.py`). El código del paquete no
   dice qué acción IAM exige ese servicio; `bedrock-mantle:CreateInference` es la que se espera para el endpoint Mantle, pero
   **no está verificada** (no se llamó a AWS). Por eso la política incluye ambos bloques. Si la primera pregunta devuelve «las credenciales
   de AWS no son válidas o no tienen permiso», mire en CloudTrail el evento `AccessDenied` (dice la acción y el recurso exactos) y
   ajuste la acción o amplíe el recurso (por ejemplo `"Resource": "*"` solo durante la prueba y luego vuelva a restringir).
2. **Clave de acceso.** En el usuario: *Security credentials > Create access key > Application running outside AWS*. Copie el
   *Access key ID* y el *Secret access key* (el secreto se muestra una sola vez).
3. **Pegarla en Render.** En el servicio, *Environment*, agregue `AWS_ACCESS_KEY_ID` y `AWS_SECRET_ACCESS_KEY` (con el Blueprint,
   Render las pide al aplicar porque están declaradas sin valor, `sync: false`). `AWS_REGION` (`us-east-1`) y `BEDROCK_MODELO`
   (`anthropic.claude-haiku-5-5`) ya vienen en `render.yaml`. Guarde y reinicie. Si Bedrock responde que el modelo necesita un
   perfil de inferencia, cambie `BEDROCK_MODELO` a `us.anthropic.claude-haiku-5-5` o a `global.anthropic.claude-haiku-5-5`.
   Alternativa: una clave de API de Bedrock en `AWS_BEARER_TOKEN_BEDROCK` (la acepta el SDK) en lugar de las dos variables de IAM.
   No escriba ninguna de estas claves en el repositorio, en `render.yaml` ni en el chat.
4. **Alerta de gasto.** En *Billing and Cost Management > Budgets > Create budget > Cost budget*, monto de 2 USD al mes, con alerta por
   correo al 80 % y al 100 %. Un presupuesto avisa, no corta el gasto: la protección que sí limita son las 20 preguntas por sesión y
   10 por minuto de la app.
5. **Créditos.** Revise en *Billing > Credits* que sus créditos de AWS cubran Amazon Bedrock y los modelos de Anthropic (algunos
   créditos promocionales excluyen productos de terceros del Marketplace). Si no los cubren, el cobro irá a su tarjeta.
6. **Después de la defensa**, desactive o borre la clave de acceso (*Security credentials > Actions > Deactivate / Delete*) y, si ya
   no lo necesita, el usuario IAM; luego borre las variables en Render.
7. **Compruebe** en la pestaña «Asistente» que el indicador diga «con Claude Haiku 5.5 (Amazon Bedrock)». Si dice «solo búsqueda», el
   aviso indica la causa (credenciales o permiso, modelo o error de la API).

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

La URL tiene la forma `https://bike-sharing-demanda.onrender.com` (Render muestra la suya arriba del servicio). La app tiene siete
pestañas: seis con modelos y el «Asistente».

- [ ] La URL abre, sin error, y se ven las siete pestañas. No aparece «La demo no pudo arrancar».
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
- [ ] **7. Asistente:** preguntar «¿Por qué el ensamble no está en producción?». Sin credenciales: modo «solo búsqueda» con la ficha 34
      entre los fragmentos. Con credenciales: el indicador dice «con Claude Haiku 5.5 (Amazon Bedrock)» o «(API de Anthropic)» y la
      respuesta cita [Ficha 34].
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
