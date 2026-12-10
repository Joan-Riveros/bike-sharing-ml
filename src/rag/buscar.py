"""Búsqueda BM25 local sobre el corpus (sin torch ni embeddings; solo numpy, scipy y scikit-learn).

Normalización para español: minúsculas, sin tildes, solo letras y dígitos, stopwords básicas y un recorte simple de plurales.
El índice se construye al cargar el JSONL (unos 170 fragmentos: milisegundos) y se reutiliza durante toda la sesión.
"""
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from src.rag import corpus

STOPWORDS = frozenset("""
a al algo algun alguna algunas alguno algunos ante aqui asi aun aunque bien cada como con contra cual cuales cuando cuanto cuantos
de del desde donde dos el ella ellas ello ellos en entre era eran es esa esas ese eso esos esta estan estar este esto estos
fue fueron ha han hay hasta la las le les lo los mas me mi mis mucho muy nada ni no nos nosotros o os otra otro otros para pero
poco por porque que quien quienes se sea segun ser si sido sin sobre solo son su sus tambien tan tanto te tiene tienen todo todos
tu tus un una unas uno unos usted y ya yo
""".split())

K1 = 1.5
B = 0.75
PESO_TITULO = 3      # el título se repite al indexar: un acierto en el título pesa más que uno en el cuerpo


def _sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


def _raiz(token: str) -> str:
    """Recorte simple de plurales (``fichas`` -> ``ficha``, ``ensambles`` -> ``ensambl``)."""
    if len(token) > 5 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def normalizar(texto: str) -> list:
    """Texto -> lista de términos (minúsculas, sin tildes, sin stopwords, plurales recortados)."""
    t = _sin_tildes(texto.lower())
    return [_raiz(w) for w in re.findall(r"[a-z0-9]+", t) if w not in STOPWORDS and (len(w) > 1 or w.isdigit())]


class Indice:
    """Índice BM25 (Okapi) sobre una lista de fragmentos ``{id, fuente, titulo, texto}``."""

    def __init__(self, fragmentos: list):
        if not fragmentos:
            raise ValueError("El corpus está vacío.")
        self.fragmentos = list(fragmentos)
        docs = [" ".join([f["titulo"]] * PESO_TITULO + [f["texto"]]) for f in self.fragmentos]
        self.vec = CountVectorizer(analyzer=normalizar)
        tf = self.vec.fit_transform(docs).tocsr().astype(np.float64)
        n = tf.shape[0]
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        self.idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))
        largo = np.asarray(tf.sum(axis=1)).ravel()
        prom = largo.mean() if largo.mean() > 0 else 1.0
        coo = tf.tocoo()
        denom = coo.data + K1 * (1.0 - B + B * largo[coo.row] / prom)
        pesos = self.idf[coo.col] * coo.data * (K1 + 1.0) / denom
        self.w = sparse.csc_matrix((pesos, (coo.row, coo.col)), shape=tf.shape)   # documentos x términos, con IDF ya aplicado
        self.vocab = self.vec.vocabulary_
        self.fuentes = np.array([f["fuente"] for f in self.fragmentos])

    def puntajes(self, pregunta: str) -> np.ndarray:
        cols = sorted({self.vocab[t] for t in normalizar(pregunta) if t in self.vocab})
        if not cols:
            return np.zeros(len(self.fragmentos))
        return np.asarray(self.w[:, cols].sum(axis=1)).ravel()

    def buscar(self, pregunta: str, k: int = 5, excluir_fuentes: tuple = ()) -> list:
        """Los ``k`` fragmentos con mayor puntaje (solo los de puntaje > 0), cada uno con la clave ``puntaje``."""
        p = self.puntajes(pregunta)
        if excluir_fuentes:
            p = np.where(np.isin(self.fuentes, list(excluir_fuentes)), -1.0, p)
        orden = np.argsort(-p, kind="stable")[:k]
        return [{**self.fragmentos[i], "puntaje": float(p[i])} for i in orden if p[i] > 0]


@lru_cache(maxsize=2)
def cargar_indice(ruta: Path = corpus.RUTA_CORPUS) -> Indice:
    """Índice del corpus versionado (``reports/app/rag_corpus.jsonl``), construido una sola vez."""
    return Indice(corpus.cargar_corpus(ruta))


def buscar(pregunta: str, k: int = 5, excluir_fuentes: tuple = (), indice: Indice = None) -> list:
    """Atajo: busca en el índice del corpus versionado (o en ``indice``)."""
    return (indice or cargar_indice()).buscar(pregunta, k, excluir_fuentes)
