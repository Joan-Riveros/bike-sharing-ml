"""Genera reports/app/rag_corpus.jsonl (corpus del asistente, S7-T5). Uso: python scripts/construir_corpus_rag.py"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag import corpus


def main() -> None:
    frs = corpus.construir_corpus()
    ruta = corpus.guardar_corpus(frs)
    print(f"{len(frs)} fragmentos -> {ruta}")
    for fuente, n in Counter(f["fuente"] for f in frs).items():
        print(f"  {fuente}: {n}")


if __name__ == "__main__":
    main()
