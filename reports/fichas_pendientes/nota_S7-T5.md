# Nota S7-T5: asistente RAG

Decisiones de diseño para revisar (no se tocaron `decisiones.md` ni el plan):

1. **Recuperación BM25 propia, sin embeddings.** `src/rag/buscar.py` (numpy, scipy y scikit-learn; `CountVectorizer` con normalización propia:
   minúsculas, sin tildes, stopwords básicas, recorte de plurales). El título se indexa 3 veces para que pese más. Índice de 166 fragmentos,
   +1.5 MB de RAM. `sentence-transformers` (mencionado como comentario en `requirements.txt`) no se usa ni se instala en Render.
2. **Corpus versionado** en `reports/app/rag_corpus.jsonl` (166 fragmentos: 90 decisiones, 24 informe, 17 README, 35 preguntas). Hay que
   regenerarlo con `python scripts/construir_corpus_rag.py` cada vez que cambien las fichas, el informe, el README o la guía de defensa.
   Una prueba comprueba que contiene las fichas 1 a 35. Las fichas de más de 1 500 caracteres se parten por campo; las líneas de los
   campos muy largos se reparten en bloques de hasta ese tamaño. Se incluyeron además las secciones «Convenciones» y la nota S7-T4 de `decisiones.md`.
3. **Evaluación**: 28 de las 35 preguntas de defensa citan fichas (las demás citan el plan o nada). Se busca **sin** el documento de
   preguntas (si no, cada pregunta recupera su propia respuesta). Acierto@5 = 0.821 y @1 = 0.286; no se ajustó nada (umbral 70 %).
   El @1 es bajo porque muchas preguntas se contestan con dos fichas vecinas (34 y 35) o con una sección del informe que repite el contenido;
   eso no se contó como acierto. Las 5 preguntas sin acierto@5 (9, 18, 24, 32 y 33) son de redacción muy distinta a la ficha. Falta medir la
   **calidad de la redacción de Claude** (requiere la API y clave).
4. **Modo con Claude**: `claude-haiku-5-5`, `output_config={"effort": "low"}`, sistema estable con `cache_control` (el sistema es corto y quizá
   no alcance el mínimo cacheable del modelo: el caché solo ayuda si lo supera, no hace daño si no), sin temperature, top_p, top_k, thinking
   ni prefill. Texto de los bloques `type == "text"`. `refusal` cae a solo búsqueda; `max_tokens` devuelve el texto cortado con aviso.
5. **Protección de costo** en memoria (se reinicia con el servicio; con varios workers cada uno tendría su contador): 500 caracteres,
   20 por sesión de Gradio y 10 por minuto globales. Solo cuentan las llamadas a Claude; la búsqueda no tiene límite. El límite que no
   depende del código es el de gasto mensual en la Consola de Claude (paso obligatorio en `docs/despliegue_render.md`).
6. **RAM**: importar `anthropic` suma unos 80 MB de RSS la primera vez que alguien pregunta con clave puesta (import perezoso). La app local
   ronda 280 MB en Windows; en Render (512 MB) conviene vigilar *Metrics* la primera vez que se use el modo con Claude.
7. **Documentos actualizados**: informe §5, estado de la pestaña, limitaciones, README y la pregunta 32 de la guía de defensa (ya no dice
   que el asistente no se implementó). El PDF del informe (`informe/informe_parte2.pdf`, si existe) no se regeneró.
8. **Pendiente del PO**: confirmar que la pestaña extra no contradice la cifra «seis pestañas» citada en otros textos (guion de demo).

## S7-T5b: Amazon Bedrock como proveedor del asistente

1. **Cliente**: `anthropic.AnthropicBedrockMantle(aws_region=..., aws_access_key=..., aws_secret_key=...)` (SDK 2.19.0, `anthropic/lib/bedrock/_mantle.py`),
   endpoint `https://bedrock-mantle.<región>.api.aws/anthropic`, firma SigV4 con `service_name="bedrock-mantle"`. Misma llamada `messages.create`
   y mismas excepciones (`anthropic.AuthenticationError`, `PermissionDeniedError`, `RateLimitError`, `APIStatusError`, `APIConnectionError`).
   También acepta una clave de API de Bedrock: `AWS_BEARER_TOKEN_BEDROCK` (constructor `api_key=`); si coexisten claves IAM y bearer, el asistente firma con las claves IAM.
2. **Proveedor**: `ASISTENTE_PROVEEDOR` (anthropic | bedrock | ninguno) > `ANTHROPIC_API_KEY` > credenciales AWS > solo búsqueda. Modelo: `BEDROCK_MODELO`
   (por defecto `anthropic.claude-haiku-5-5`; alternativas `us.` y `global.` si pide perfil de inferencia). Región: `AWS_REGION` (por defecto `us-east-1`).
3. **Dependencia nueva**: `anthropic[bedrock]==2.19.0` (extra que trae `boto3>=1.28.57,<2` y `botocore>=1.31.57,<2`). No estaban instalados en el `.venv` (no se instalaron):
   las pruebas usan cliente simulado. El cliente se construye sin boto; boto3/botocore se importan en la primera petición firmada (primera pregunta). Con bearer token no hacen falta.
4. **Sin verificar (requiere AWS real)**: (a) la acción IAM que exige el servicio `bedrock-mantle` (la política de `docs/despliegue_render.md` incluye `bedrock-mantle:CreateInference`
   además de `bedrock:InvokeModel*`; si da AccessDenied, CloudTrail dice la acción exacta); (b) si Bedrock acepta `output_config` y `cache_control` en el system: si respondiera 400,
   el asistente no se rompe (cae a solo búsqueda con el código del error); habría que quitarlos para Bedrock; (c) el id de modelo con o sin perfil de inferencia; (d) la RAM de boto3/botocore en Render.
5. Mensaje cuando fallan las credenciales o el permiso: «las credenciales de AWS no son válidas o no tienen permiso bedrock:InvokeModel».