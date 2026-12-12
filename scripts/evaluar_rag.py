"""Evalúa la recuperación del asistente (S7-T5), sin llamar a ninguna API.

Para cada pregunta de ``docs/preguntas_defensa_parte2.md`` que cita fichas en su respuesta, comprueba si algún fragmento de esas
fichas aparece entre los k primeros. Para que no sea trivial, la búsqueda EXCLUYE el propio documento de preguntas (si no, cada
pregunta encontraría su respuesta). Las citas de rango («fichas 25 a 32») se ignoran. Salida: reports/parte2/S7-T5_eval_recuperacion.json.
Uso: python scripts/evaluar_rag.py [--etiqueta texto]
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag import buscar, corpus

SALIDA = Path(__file__).resolve().parents[1] / "reports" / "parte2" / "S7-T5_eval_recuperacion.json"
CITA = re.compile(r"[Ff]ichas? (\d+(?:(?:, | y )\d+)*)(?!\d| a \d)")


def fichas_citadas(texto: str) -> set:
    return {int(n) for m in CITA.finditer(texto) for n in re.findall(r"\d+", m.group(1))}


def preguntas() -> list:
    salida = []
    for fr in corpus.fragmentos_preguntas():
        pregunta = re.sub(r"^Pregunta de defensa: \d+\.\s*", "", fr["titulo"])
        # el título lleva el prefijo y el número; el cuerpo es la respuesta
        salida.append({"id": fr["id"], "pregunta": pregunta, "fichas": sorted(fichas_citadas(fr["texto"]))})
    return salida


def evaluar(k: int = 5) -> dict:
    if not (corpus.RAIZ / corpus.FUENTES["preguntas"]).exists():
        raise SystemExit("Falta docs/preguntas_defensa_parte2.md (documento interno, no versionado): no hay preguntas para evaluar.")
    idx = buscar.cargar_indice()
    filas, acierto1, acierto_k = [], 0, 0
    for p in preguntas():
        if not p["fichas"]:
            continue
        objetivo = {f"ficha-{n}" for n in p["fichas"]}
        res = idx.buscar(p["pregunta"], k, excluir_fuentes=(corpus.FUENTES["preguntas"],))
        ids = [r["id"] for r in res]
        base = [re.sub(r"-p\d+$", "", i) for i in ids]
        rangos = [j + 1 for j, b in enumerate(base) if b in objetivo]
        primero = rangos[0] if rangos else None
        acierto1 += primero == 1
        acierto_k += primero is not None
        filas.append({**p, "rango_primer_acierto": primero, "recuperados": ids})
    n = len(filas)
    return {"k": k, "n_preguntas_evaluadas": n, "n_preguntas_total": len(preguntas()), "acierto_at_1": round(acierto1 / n, 4),
            f"acierto_at_{k}": round(acierto_k / n, 4), "aciertos_at_1": acierto1, f"aciertos_at_{k}": acierto_k, "filas": filas}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiqueta", default="final")
    ap.add_argument("--guardar", action="store_true")
    a = ap.parse_args()
    r = evaluar()
    print(f"[{a.etiqueta}] n={r['n_preguntas_evaluadas']} acierto@1={r['acierto_at_1']:.3f} acierto@5={r['acierto_at_5']:.3f}")
    for f in r["filas"]:
        print(f"  {f['id']:<12} fichas={f['fichas']} rango={f['rango_primer_acierto']} {f['pregunta'][:60]}")
    if a.guardar:
        previo = json.loads(SALIDA.read_text(encoding="utf-8")) if SALIDA.exists() else {}
        previo[a.etiqueta] = r
        SALIDA.parent.mkdir(parents=True, exist_ok=True)
        SALIDA.write_text(json.dumps(previo, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
