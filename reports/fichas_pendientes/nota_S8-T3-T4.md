# Nota S8-T3 + S8-T4 (despliegue en Render): decisiones tomadas por el agente

No es una ficha de `reports/decisiones.md`; el PO decide si alguna pasa a ficha.

1. **Hosting.** Render (Web Service, plan free, desde `main`), por autorización del profesor. Sin cambios en modelos ni métricas.
2. **Producción.** Se queda con LightGBM (`prod/lgbm.joblib`), con respaldo `prod/lgbm_sin_lags.joblib`. `scripts/publicar_hf.py` ya lista
   ambos archivos (verificado con `--dry-run`); no se publicó nada. Subirlos es un paso del usuario (ver `docs/despliegue_render.md`). No se
   reentrenó `lgbm_semillas` para producción.
3. **Sin torch.** `requirements-render.txt` no trae torch, chronos ni xgboost (la app no usa xgboost al inferir). La app ya oculta
   GRU, TCN, Chronos-2 y el ensamble si faltan; ahora lo avisa en «Reproducir un día real» y «Próxima semana» con el texto acordado.
   `app/modelos_hf.py` tampoco descarga `dl/*.pt` cuando torch no está instalado.
4. **Arranque.** `app/app.py` usa `0.0.0.0:$PORT` solo si existe `PORT`; sin la variable el arranque local no cambia. Si la descarga de
   modelos falla (sin `HF_TOKEN`, token rechazado, sin red, carpeta no escribible) la app muestra una página de error con el motivo y lo
   escribe en el log, en vez de caerse con un traceback. El servicio queda «sano» ante Render aunque la demo esté caída: se decidió así
   para que el motivo se vea en la URL; el PO puede preferir que el proceso termine con error (cambiar `construir_demo`).
5. **Banda asimétrica del simulador.** Percentiles 10 y 90 del error firmado del total diario (`real/predicho - 1`), por día de horizonte,
   de validación (fechas <= 2012-06-30). Se regeneró `reports/app/error_horizonte_todos.csv` con `python scripts/error_horizonte.py --todos`;
   solo se agregaron dos columnas (`err_firmado_p10`, `err_firmado_p90`), las demás cifras no cambiaron. `error_horizonte.csv` (usado por
   «Próxima semana») no se tocó. La banda se aplica por hora como `prediccion * (1 + p)`, con p10 acotado a <= 0 y p90 a >= 0.
6. **Seis pestañas, no siete.** El plan habla de siete; la séptima (Asistente RAG, S7-T5) es un extra y no existe. La lista de verificación
   de la guía cubre las seis.
7. **Memoria.** Medida en Windows (conjunto de trabajo): unos 270 MB con producción y evaluación cargadas. En Linux puede variar unas
   decenas de MB; `render.yaml` fija `MALLOC_ARENA_MAX=2` para contenerla.
8. **Disco efímero.** Los modelos (unos 15 MB) se bajan en cada arranque en frío; no se usa disco persistente (no existe en el plan free).
