"""Embeddings y representaciones del día (plan de la Parte II, S6-T6, ficha 31).

Tres representaciones del día, todas con información disponible a las 00:00 del día ``d``:
  - ``h``: estado oculto del codificador GRU del historial (336 h anteriores a ``d``); ``dia_completo`` = ``h`` concatenado
    con el promedio de los 24 vectores de hora futura (embeddings de entidad + clima de ``d``, también conocidos a las 00:00);
  - ``ae``: autoencoder pequeño (cuello de botella de 16) sobre historial + clima/calendario de las 24 h de ``d``;
  - ``calendario``: referencia sin aprendizaje (clima medio, día de la semana, laboral, feriado, estación, mes).

Control de fuga (plan §2.2): la GRU, el autoencoder, el escalado de las numéricas y la estandarización de cada
representación se ajustan SOLO con días hasta ``ULTIMO_DIA_TRAIN`` (2012-06-30); los días posteriores solo se transforman.
Para la métrica proxy de días análogos se usan además modelos ajustados con días anteriores a la ventana de evaluación
(``hasta`` menor), de modo que los días evaluados no hayan sido vistos por la red.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from torch import nn

from config.config import CONFIG
from src.dl import datos as dd
from src.dl.entrenar import VARIANTES, entrenar_red, fijar_semilla
from src.dl.modelos import GRUDemanda

ULTIMO_DIA_TRAIN = pd.Timestamp("2012-06-30")
RUTA_PT = CONFIG["dir_models"] / "dl" / "gru_embeddings.pt"
DIM_AE = 16
DIAS_INCOMPLETOS = dd.VENTANA_HIST // dd.HORAS_DIA  # 14: los primeros días de 2011 no tienen 336 h de historial
ENTIDADES = ("hr", "weekday", "weathersit", "hr_workingday")


# ---------------------------------------------------------------------------------------------- días y GRU
def dias_todos(tabla: pd.DataFrame = None) -> pd.DatetimeIndex:
    """Los 731 días 2011-2012 (fecha a las 00:00)."""
    tabla = dd.tabla_horaria() if tabla is None else tabla
    return tabla.index[::dd.HORAS_DIA]


def dias_entrenamiento(hasta=ULTIMO_DIA_TRAIN, tabla: pd.DataFrame = None) -> pd.DatetimeIndex:
    """Días con al menos una hora de demanda observada y fecha <= ``hasta`` (nunca días del test)."""
    tabla = dd.tabla_horaria() if tabla is None else tabla
    dias = dias_todos(tabla)
    con_dato = tabla["cnt"].notna().groupby(tabla.index.normalize()).any().reindex(dias).to_numpy()
    return dias[(dias <= pd.Timestamp(hasta)) & con_dato]


def es_incompleto(dias, tabla: pd.DataFrame = None) -> np.ndarray:
    """``True`` si el día no tiene las 336 h de historial (los primeros 14 días de la serie)."""
    tabla = dd.tabla_horaria() if tabla is None else tabla
    pos = np.array([tabla.index.get_loc(d) for d in pd.DatetimeIndex(dias)])
    return pos < dd.VENTANA_HIST


def entrenar_gru_completa(semilla: int = 1, hasta=ULTIMO_DIA_TRAIN, ruta=RUTA_PT, config: dict = None,
                          verbose: bool = False) -> GRUDemanda:
    """Entrena UNA GRU con la configuración de ``gru_con_yr`` sobre los días de train hasta ``hasta``.

    Early stopping con el último 10 % cronológico de esos días; el escalador se ajusta solo con los días de ajuste.
    Guarda pesos, configuración y escalador en ``ruta`` (``models/dl/gru_embeddings.pt``, ignorado por Git) y devuelve
    el modelo, con los atributos ``escalador`` (``EscaladorFold``) e ``info`` (curvas y tiempos).
    """
    config = {**VARIANTES["gru_con_yr"]} if config is None else config
    torch.set_num_threads(min(int(config.get("hilos", 8)), 8))
    tabla = dd.tabla_horaria()
    dias_train = dias_entrenamiento(hasta, tabla)
    assert dias_train.max() <= pd.Timestamp(hasta)
    dias_fit, dias_es = dd.separar_early_stopping(dias_train, config["frac_es"])
    esc = dd.EscaladorFold().fit(dias_fit, tabla)
    t_fit, _ = dd.muestras(dias_fit, esc, tabla)
    t_es, _ = dd.muestras(dias_es, esc, tabla)
    modelo, info = entrenar_red(t_fit, t_es, config, semilla, verbose)
    modelo.escalador, modelo.info = esc, {**info, "n_fit": len(dias_fit), "n_es": len(dias_es), "hasta": str(pd.Timestamp(hasta).date())}
    if ruta is not None:
        guardar_gru(modelo, config, semilla, ruta)
    return modelo


def guardar_gru(modelo: GRUDemanda, config: dict, semilla: int, ruta=RUTA_PT) -> None:
    """Guarda pesos, configuración y parámetros del escalador de ``modelo`` en ``ruta``."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    p = modelo.escalador.parametros
    torch.save({"state": modelo.state_dict(), "config": config, "semilla": semilla, "info": modelo.info,
                "escalador": {k: np.asarray(v).tolist() for k, v in p.items()}}, ruta)


def cargar_gru(ruta=RUTA_PT) -> GRUDemanda:
    """Carga el modelo guardado por ``entrenar_gru_completa`` (con ``escalador`` e ``info``)."""
    d = torch.load(ruta, map_location="cpu", weights_only=True)
    c = d["config"]
    modelo = GRUDemanda(**{k: c[k] for k in ("hidden", "dropout_entrada", "dim_cabeza", "dropout_cabeza",
                                              "usar_historial", "excluir_categoricas")})
    modelo.load_state_dict(d["state"])
    modelo.eval()
    esc = dd.EscaladorFold()
    e = d["escalador"]
    esc.media_num, esc.std_num = np.asarray(e["media_num"]), np.asarray(e["std_num"])
    esc.media_hist, esc.std_hist = float(e["media_hist"]), float(e["std_hist"])
    modelo.escalador, modelo.info = esc, d["info"]
    return modelo


@torch.no_grad()
def embeddings_dia(modelo: GRUDemanda, escalador: dd.EscaladorFold = None, tabla: pd.DataFrame = None,
                   dias=None) -> dict:
    """Vectores del día de la GRU para ``dias`` (por defecto los 731 días).

    Devuelve un dict con ``dias``, ``h`` (n, hidden: codificador del historial, solo información anterior a las
    00:00 del día), ``dia_completo`` (n, hidden + dim_hora: ``h`` y el promedio de los 24 vectores de hora futura,
    que usan clima y calendario del día, conocidos a las 00:00) e ``incompleto`` (historial < 336 h).
    """
    escalador = modelo.escalador if escalador is None else escalador
    tabla = dd.tabla_horaria() if tabla is None else tabla
    dias = dias_todos(tabla) if dias is None else pd.DatetimeIndex(dias)
    t = escalador.transform(dias, tabla)  # el propio transform verifica que el historial es anterior a las 00:00
    for j, d in enumerate(dias):
        i0 = tabla.index.get_loc(d)
        assert tabla.index[max(i0 - dd.VENTANA_HIST, 0):i0].max() < d if i0 > 0 else True
    modelo.eval()
    h = modelo.embedding_dia(t["hist"]).numpy()
    vh = modelo.vector_hora(t["fut_num"], t["fut_cat"]).mean(1).numpy()
    return {"dias": dias, "h": h, "dia_completo": np.concatenate([h, vh], axis=1), "incompleto": es_incompleto(dias, tabla)}


def pesos_entidad(modelo: GRUDemanda) -> dict:
    """Embeddings de entidad ``hr``, ``weekday``, ``weathersit`` y ``hr_workingday`` como arrays de numpy."""
    w = modelo.pesos_embeddings()
    return {c: w[c].numpy() for c in ENTIDADES}


# ---------------------------------------------------------------------------------------------- autoencoder
def entradas_autoencoder(t: dict) -> tuple:
    """Matriz de entrada del autoencoder y límites de sus bloques, desde los tensores de ``EscaladorFold.transform``.

    Bloques: historial 336 h (log1p estandarizado, 0 donde falta), clima de 24 h estandarizado (96), ``weathersit`` por
    hora (24, escalado a 0-1), calendario del día (día de la semana en one-hot, laboral, feriado, estación en one-hot y
    mes como seno/coseno: 15). Solo usa lo conocido a las 00:00 del día. Devuelve ``(X, bloques)``.
    """
    cat = t["fut_cat"]
    n = cat.shape[0]
    col = {c: dd.CATEGORICAS.index(c) for c in dd.CATEGORICAS}
    hist = t["hist"][..., 0]
    clima = t["fut_num"].reshape(n, -1)
    wsit = cat[..., col["weathersit"]].float() / 2.0
    wd = torch.nn.functional.one_hot(cat[:, 0, col["weekday"]], 7).float()
    lab = cat[:, 0, col["workingday"]].float().unsqueeze(1)
    fer = cat[:, 0, col["holiday"]].float().unsqueeze(1)
    est = torch.nn.functional.one_hot(cat[:, 0, col["season"]], 4).float()
    ang = 2 * np.pi * cat[:, 0, col["mnth"]].float() / 12
    mes = torch.stack([torch.sin(ang), torch.cos(ang)], 1)
    cal = torch.cat([wd, lab, fer, est, mes], 1)
    partes = [hist, clima, wsit, cal]
    bloques, a = [], 0
    for p in partes:
        bloques.append((a, a + p.shape[1]))
        a += p.shape[1]
    return torch.cat(partes, 1), bloques


def entradas_calendario(t: dict) -> np.ndarray:
    """Referencia simple sin aprendizaje: clima medio del día, fracción de horas por ``weathersit``, calendario (15): 22 columnas."""
    cat = t["fut_cat"]
    n = cat.shape[0]
    wsit = torch.nn.functional.one_hot(cat[..., dd.CATEGORICAS.index("weathersit")], 3).float().mean(1)
    X, _ = entradas_autoencoder(t)
    cal = X[:, -15:]
    return torch.cat([t["fut_num"].mean(1), wsit, cal], 1).numpy()


class AutoencoderDia(nn.Module):
    """Autoencoder denso: ``entrada -> ancho -> 16 -> ancho -> entrada``. ``codificar`` devuelve el vector del día."""

    def __init__(self, n_entrada: int, bloques, ancho: int = 128, dim: int = DIM_AE):
        super().__init__()
        self.bloques = list(bloques)
        self.enc = nn.Sequential(nn.Linear(n_entrada, ancho), nn.ReLU(), nn.Linear(ancho, dim))
        self.dec = nn.Sequential(nn.Linear(dim, ancho), nn.ReLU(), nn.Linear(ancho, n_entrada))

    def codificar(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dec(self.enc(x))

    def perdida(self, x: torch.Tensor) -> torch.Tensor:
        """MSE promediando con el mismo peso cada bloque (el historial tiene 336 columnas y dominaría el promedio)."""
        r = (self.forward(x) - x) ** 2
        return torch.stack([r[:, a:b].mean() for a, b in self.bloques]).mean()


def entrenar_autoencoder(dias_fit, dias_es, escalador: dd.EscaladorFold, semilla: int = 1, tabla: pd.DataFrame = None,
                         lr: float = 1e-3, weight_decay: float = 1e-4, batch: int = 32, max_epocas: int = 300,
                         paciencia: int = 20, ancho: int = 128, dim: int = DIM_AE) -> AutoencoderDia:
    """Entrena el autoencoder solo con ``dias_fit`` y para por early stopping con ``dias_es`` (últimos días de train)."""
    import copy
    tabla = dd.tabla_horaria() if tabla is None else tabla
    Xf, bloques = entradas_autoencoder(escalador.transform(dias_fit, tabla))
    Xe, _ = entradas_autoencoder(escalador.transform(dias_es, tabla))
    fijar_semilla(semilla)
    ae = AutoencoderDia(Xf.shape[1], bloques, ancho, dim)
    opt = torch.optim.Adam(ae.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(semilla)
    mejor, estado, sin = float("inf"), None, 0
    t0 = time.perf_counter()
    for ep in range(1, max_epocas + 1):
        ae.train()
        orden = torch.randperm(len(Xf), generator=gen)
        for i in range(0, len(Xf), batch):
            x = Xf[orden[i:i + batch]]
            opt.zero_grad()
            ae.perdida(x).backward()
            opt.step()
        ae.eval()
        with torch.no_grad():
            pe = float(ae.perdida(Xe))
        if pe < mejor - 1e-7:
            mejor, estado, sin, mejor_ep = pe, copy.deepcopy(ae.state_dict()), 0, ep
        else:
            sin += 1
            if sin >= paciencia:
                break
    ae.load_state_dict(estado)
    ae.eval()
    ae.info = {"mejor_epoca": mejor_ep, "epocas": ep, "perdida_es": mejor, "segundos": time.perf_counter() - t0,
               "n_fit": len(dias_fit), "n_es": len(dias_es)}
    return ae


@torch.no_grad()
def embedding_autoencoder(ae: AutoencoderDia, escalador: dd.EscaladorFold, tabla: pd.DataFrame = None, dias=None) -> np.ndarray:
    """Vector de 16 dimensiones de cada día (``dias`` por defecto los 731)."""
    tabla = dd.tabla_horaria() if tabla is None else tabla
    dias = dias_todos(tabla) if dias is None else pd.DatetimeIndex(dias)
    X, _ = entradas_autoencoder(escalador.transform(dias, tabla))
    ae.eval()
    return ae.codificar(X).numpy()


def referencia_calendario(escalador: dd.EscaladorFold, tabla: pd.DataFrame = None, dias=None) -> np.ndarray:
    """Vector de la referencia simple (22 columnas) de cada día; usa el mismo escalado de ``escalador``."""
    tabla = dd.tabla_horaria() if tabla is None else tabla
    dias = dias_todos(tabla) if dias is None else pd.DatetimeIndex(dias)
    return entradas_calendario(escalador.transform(dias, tabla))


# ---------------------------------------------------------------------------------------------- estandarización
class Estandarizador:
    """Media y desviación por columna ajustadas solo con las filas de train (columnas constantes quedan en 0)."""

    def fit(self, X: np.ndarray) -> "Estandarizador":
        self.media = X.mean(0)
        s = X.std(0)
        self.std = np.where(s > 1e-8, s, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.media) / self.std


# ---------------------------------------------------------------------------------------------- clustering
def kmeans_silueta(Z_train: np.ndarray, ks=range(2, 9), semilla: int = 42) -> dict:
    """K-Means (``n_init=10``) sobre ``Z_train``: ``{k: (modelo, silueta euclídea)}``."""
    out = {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=semilla).fit(Z_train)
        out[k] = (km, float(silhouette_score(Z_train, km.labels_)))
    return out


def estabilidad_clusters(Z_train: np.ndarray, dias_train, k: int, n_boot: int = 20, semilla: int = 42) -> dict:
    """ARI frente al modelo base con (a) semillas distintas, (b) remuestreos bootstrap y (c) ajuste solo con 2011
    asignando todo el train, como la ficha 11. Devuelve medias y mínimos."""
    base = KMeans(n_clusters=k, n_init=10, random_state=semilla).fit(Z_train)
    rng = np.random.default_rng(semilla)
    sem = [adjusted_rand_score(base.labels_, KMeans(n_clusters=k, n_init=10, random_state=s).fit(Z_train).labels_)
           for s in (1, 7, 123)]
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(Z_train), len(Z_train))
        km = KMeans(n_clusters=k, n_init=10, random_state=int(rng.integers(1e6))).fit(Z_train[i])
        boot.append(adjusted_rand_score(base.labels_, km.predict(Z_train)))
    m2011 = np.asarray(pd.DatetimeIndex(dias_train).year == 2011)
    ari_2011 = adjusted_rand_score(base.labels_, KMeans(n_clusters=k, n_init=10, random_state=semilla)
                                   .fit(Z_train[m2011]).predict(Z_train))
    return {"k": k, "semillas": float(np.mean(sem)), "bootstrap": float(np.mean(boot)), "bootstrap_min": float(np.min(boot)),
            "2011_a_todo": float(ari_2011)}


# ---------------------------------------------------------------------------------------------- días análogos (proxy)
def matriz_cnt(tabla: pd.DataFrame = None) -> tuple:
    """``(C, N)``: ``C`` (731, 24) con la demanda horaria (NaN si falta) y ``N`` (731,) con el nivel reciente de cada día
    (media de las 168 h anteriores a las 00:00, solo horas con dato; con menos historial, el que haya)."""
    tabla = dd.tabla_horaria() if tabla is None else tabla
    cnt = tabla["cnt"].to_numpy(float)
    C = cnt.reshape(-1, dd.HORAS_DIA)
    N = np.array([np.nanmean(cnt[max(i - 168, 0):i]) if i > 0 else np.nan for i in range(0, len(cnt), dd.HORAS_DIA)])
    return C, N


def prediccion_analogos(Z: np.ndarray, i: int, C: np.ndarray, N: np.ndarray, k: int = 7, desde: int = DIAS_INCOMPLETOS) -> np.ndarray:
    """Curva de 24 h del día ``i`` como perfil medio de sus ``k`` vecinos por coseno entre los días ``desde <= j < i``
    (solo anteriores), cada uno reescalado por ``N[i] / N[j]`` (nivel de los 7 días previos)."""
    cand = np.arange(desde, i)
    cand = cand[np.isfinite(N[cand]) & (N[cand] > 0)]
    zi = Z[i] / (np.linalg.norm(Z[i]) + 1e-12)
    zc = Z[cand] / (np.linalg.norm(Z[cand], axis=1, keepdims=True) + 1e-12)
    vec = cand[np.argsort(-(zc @ zi))[:k]]
    perfiles = C[vec] * (N[i] / N[vec])[:, None]
    return np.nanmean(perfiles, axis=0)


def rmsle_analogos(Z: np.ndarray, indices, C: np.ndarray, N: np.ndarray, k: int = 7) -> pd.DataFrame:
    """Por cada día de ``indices``: predicción por análogos y su error cuadrático en ``log1p`` sobre las horas con dato.
    Devuelve un DataFrame con ``dia`` (posición), ``sse`` y ``n`` (horas válidas)."""
    filas = []
    for i in indices:
        p = prediccion_analogos(Z, i, C, N, k)
        ok = ~np.isnan(C[i]) & ~np.isnan(p)
        e = np.log1p(np.clip(p[ok], 0, None)) - np.log1p(C[i][ok])
        filas.append({"dia": i, "sse": float((e ** 2).sum()), "n": int(ok.sum())})
    return pd.DataFrame(filas)


def rmsle_perfil_previo(indices, C: np.ndarray, N: np.ndarray, tabla_dias: int = 7) -> pd.DataFrame:
    """Referencia sin representación: perfil medio por hora de los 7 días previos (sin reescalar, ya está a su nivel)."""
    filas = []
    for i in indices:
        p = np.nanmean(C[i - tabla_dias:i], axis=0)
        ok = ~np.isnan(C[i]) & ~np.isnan(p)
        e = np.log1p(p[ok]) - np.log1p(C[i][ok])
        filas.append({"dia": i, "sse": float((e ** 2).sum()), "n": int(ok.sum())})
    return pd.DataFrame(filas)


def rmsle_global(df: pd.DataFrame) -> float:
    """RMSLE agrupado sobre todas las horas de ``rmsle_analogos``."""
    return float(np.sqrt(df["sse"].sum() / df["n"].sum()))
