"""Corpus del asistente: trocea la documentación del proyecto en fragmentos con id, fuente, título y texto.

Fuentes: ``reports/decisiones.md`` (una ficha por fragmento; las largas se parten por campo), ``informe/informe_parte2.md``
(por sección ``##``/``###``), ``README.md`` (por sección) y, si existe en local, ``docs/preguntas_defensa_parte2.md`` (por pregunta; no se versiona).
El resultado se versiona en ``reports/app/rag_corpus.jsonl`` (``scripts/construir_corpus_rag.py``); la app solo lo lee.
"""
import json
import re
import unicodedata
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
RUTA_CORPUS = RAIZ / "reports" / "app" / "rag_corpus.jsonl"
MAX_FICHA = 1500          # una ficha más larga se parte por campo
MAX_SECCION = 2500        # una sección más larga se parte por párrafos
MIN_TEXTO = 40
FUENTES = {"decisiones": "reports/decisiones.md", "informe": "informe/informe_parte2.md",
           "readme": "README.md", "preguntas": "docs/preguntas_defensa_parte2.md"}

_CAMPO = re.compile(r"^[A-Za-zÁÉÍÓÚáéíóúñ][^:\n]{0,45}:\s")


def _leer(ruta: Path) -> str:
    return Path(ruta).read_text(encoding="utf-8").replace("﻿", "").replace("\r\n", "\n")


def _secciones(texto: str, niveles: tuple) -> list:
    """Divide en (título, cuerpo) por encabezados de los niveles dados; ignora los # dentro de bloques de código."""
    salida, titulo, cuerpo, en_codigo = [], None, [], False
    patron = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
    for linea in texto.split("\n"):
        if linea.startswith("```"):
            en_codigo = not en_codigo
        m = None if en_codigo else patron.match(linea)
        if m and len(m.group(1)) in niveles:
            if titulo is not None:
                salida.append((titulo, "\n".join(cuerpo).strip()))
            titulo, cuerpo = m.group(2), []
        elif titulo is not None:
            cuerpo.append(linea)
    if titulo is not None:
        salida.append((titulo, "\n".join(cuerpo).strip()))
    return salida


def _unidades(cuerpo: str, por_campo: bool) -> list:
    """Unidades atómicas (etiqueta, texto): un campo de la ficha o un párrafo."""
    unidades = []
    previa_vacia = True
    for linea in cuerpo.split("\n"):
        if por_campo:
            nueva = bool(_CAMPO.match(linea)) or not unidades
            etiqueta = linea.split(":")[0].strip() if _CAMPO.match(linea) else ""
        else:
            nueva = (previa_vacia and linea.strip() != "") or not unidades
            etiqueta = ""
        if nueva:
            unidades.append([etiqueta, linea])
        else:
            unidades[-1][1] += "\n" + linea
        previa_vacia = linea.strip() == ""
    return [(e, t) for e, t in unidades]


def _unidades_acotadas(cuerpo: str, maximo: int, por_campo: bool) -> list:
    """Como ``_unidades``, pero una unidad más larga que ``maximo`` se parte por líneas (conserva la etiqueta del campo)."""
    salida = []
    for et, txt in _unidades(cuerpo, por_campo):
        if len(txt) <= maximo:
            salida.append((et, txt))
            continue
        salida += [(et, linea) for linea in txt.split("\n")]
    return salida


def _partir(cuerpo: str, maximo: int, por_campo: bool) -> list:
    """Parte un cuerpo largo en bloques de hasta ``maximo`` caracteres; devuelve (etiqueta, texto)."""
    if len(cuerpo) <= maximo:
        return [("", cuerpo)]
    bloques, actual, etiqueta = [], "", ""
    for et, txt in _unidades_acotadas(cuerpo, maximo, por_campo):
        if actual and len(actual) + len(txt) > maximo:
            bloques.append((etiqueta, actual.strip()))
            actual = ""
        if not actual:
            etiqueta = et
        actual += txt + "\n"
    if actual.strip():
        bloques.append((etiqueta, actual.strip()))
    return bloques


def _limpiar_titulo_ficha(titulo: str) -> str:
    """«Ficha 30 — Ensamble final (borrador S6-T5; ...)» -> «Ficha 30 — Ensamble final»."""
    return re.sub(r"\s*\((?:borrador|S\d)[^)]*\)\s*$", "", titulo).strip()


def _fragmentos_seccion(fuente: str, prefijo: str, titulo: str, cuerpo: str, maximo: int, por_campo: bool, ident: str) -> list:
    bloques = _partir(cuerpo, maximo, por_campo)
    salida = []
    for i, (etiqueta, txt) in enumerate(bloques, 1):
        if len(txt) < MIN_TEXTO:
            continue
        t = titulo if len(bloques) == 1 else f"{titulo} (parte {i} de {len(bloques)}{': ' + etiqueta if etiqueta else ''})"
        salida.append({"id": ident if len(bloques) == 1 else f"{ident}-p{i}", "fuente": fuente, "titulo": f"{prefijo}{t}".strip(), "texto": txt})
    return salida


def fragmentos_decisiones(ruta: Path = None) -> list:
    ruta = ruta or RAIZ / FUENTES["decisiones"]
    salida = []
    for titulo, cuerpo in _secciones(_leer(ruta), (1, 2)):
        m = re.match(r"Ficha (\d+)\s+—", titulo)
        if m:
            salida += _fragmentos_seccion(FUENTES["decisiones"], "", _limpiar_titulo_ficha(titulo), cuerpo, MAX_FICHA, True, f"ficha-{int(m.group(1))}")
        elif titulo.startswith(("Convenciones", "Nota")):
            ascii_ = unicodedata.normalize("NFD", titulo.lower()).encode("ascii", "ignore").decode()
            ident = "decisiones-" + re.sub(r"[^a-z0-9]+", "-", ascii_).strip("-")[:70]
            salida += _fragmentos_seccion(FUENTES["decisiones"], "Decisiones: ", titulo, cuerpo, MAX_SECCION, False, ident)
    return salida


def _fragmentos_documento(clave: str, prefijo: str, niveles: tuple, ruta: Path = None) -> list:
    ruta = ruta or RAIZ / FUENTES[clave]
    salida = []
    for i, (titulo, cuerpo) in enumerate(_secciones(_leer(ruta), niveles), 1):
        salida += _fragmentos_seccion(FUENTES[clave], prefijo, titulo, cuerpo, MAX_SECCION, False, f"{clave}-{i}")
    return salida


def fragmentos_informe(ruta: Path = None) -> list:
    return _fragmentos_documento("informe", "Informe: ", (2, 3), ruta)


def fragmentos_readme(ruta: Path = None) -> list:
    return _fragmentos_documento("readme", "README: ", (2, 3), ruta)


def fragmentos_preguntas(ruta: Path = None) -> list:
    ruta = ruta or RAIZ / FUENTES["preguntas"]
    salida = []
    if not Path(ruta).exists():  # documento interno de la defensa: opcional, no se versiona
        return salida
    for titulo, cuerpo in _secciones(_leer(ruta), (3,)):
        m = re.match(r"(\d+)\.\s*(.*)", titulo)
        if m:
            salida += _fragmentos_seccion(FUENTES["preguntas"], "Pregunta de defensa: ", f"{m.group(1)}. {m.group(2)}", cuerpo, MAX_SECCION, False, f"pregunta-{int(m.group(1))}")
    return salida


def construir_corpus() -> list:
    return fragmentos_decisiones() + fragmentos_informe() + fragmentos_readme() + fragmentos_preguntas()


def guardar_corpus(fragmentos: list, ruta: Path = RUTA_CORPUS) -> Path:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", encoding="utf-8", newline="\n") as f:
        for fr in fragmentos:
            f.write(json.dumps(fr, ensure_ascii=False) + "\n")
    return ruta


def cargar_corpus(ruta: Path = RUTA_CORPUS) -> list:
    """Lee el JSONL versionado. ``FileNotFoundError`` con instrucciones si falta."""
    if not Path(ruta).exists():
        raise FileNotFoundError(f"Falta {ruta}. Genérelo con `python scripts/construir_corpus_rag.py`.")
    with Path(ruta).open(encoding="utf-8") as f:
        return [json.loads(linea) for linea in f if linea.strip()]
