"""Días análogos como respaldo de predicción (plan de la Parte II, S7-T1, ficha 32).

Idea: cuando no hay demanda reciente (faltan los lags), se busca en el pasado los ``k`` días más parecidos al día a
predecir (misma clase de clima y calendario) y se predice con su perfil medio de 24 h. Todo con lo conocido a las 00:00:

  - Vector del día: representación ya exportada por S6-T6 (``reports/parte2``): ``autoencoder`` (16, aprendido) o
    ``calendario`` (22, referencia sin aprendizaje). Ambos se estandarizaron con días de train (<= 2012-06-30);
    los días posteriores solo se transforman.
  - Búsqueda: ``NearestNeighbors`` con distancia coseno, SOLO entre días estrictamente anteriores al día a predecir,
    con historial completo (se excluyen los 14 primeros días de 2011) y con demanda en el historial entregado.
  - Predicción: perfil medio de los ``k`` análogos. Reescalado (``reescalado="nivel"``): cada análogo se multiplica por
    ``nivel(día a predecir) / nivel(análogo)``, con nivel = media de las 168 h anteriores (mismo reescalado que el proxy de
    ``src/dl/embeddings.py``). Sin demanda reciente el nivel del día a predecir es el último nivel conocido: la ventana de
    168 h que termina en la última hora observada del historial entregado (si el historial llega a las 23 h del día
    anterior, es el nivel reciente de siempre). Con ``reescalado="ninguno"`` el nivel viene de los propios análogos.

Los candidatos salen del propio ``historial_cnt`` que recibe ``predecir_dia`` (no de un archivo externo): así el predictor
nunca usa demanda que el llamador no declaró conocida (por ejemplo, al encadenar una semana).
Este módulo no importa torch al cargarse; las funciones de evaluación (``oof_analogos``) lo importan solo cuando se usan.
"""
import numpy as np
import pandas as pd

from config.config import CONFIG
from src import predict
from src.servicio import Predictor

REPRESENTACIONES = ("autoencoder", "calendario")
K_DEFECTO = 7
HORAS_DIA = 24
VENTANA_NIVEL = 168
DIAS_INCOMPLETOS = 14                    # los 14 primeros días de 2011 no tienen 336 h de historial
MIN_HORAS_DIA = 12                       # un candidato necesita al menos 12 de sus 24 horas observadas
DIR_PARTE2 = CONFIG["dir_reports"] / "parte2"
RUTAS_VECTORES = {"autoencoder": DIR_PARTE2 / "embeddings_dia_aprendido.csv",
                  "calendario": DIR_PARTE2 / "embeddings_dia.csv"}


# ----------------------------------------------------------------------------------------------- vectores y niveles
def cargar_vectores(representacion: str, ruta=None) -> pd.DataFrame:
    """Vectores del día (columnas ``e00``...) indexados por fecha, con la columna ``historial_incompleto``."""
    if representacion not in REPRESENTACIONES:
        raise ValueError(f"Representación desconocida: {representacion!r}. Opciones: {REPRESENTACIONES}")
    ruta = RUTAS_VECTORES[representacion] if ruta is None else ruta
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}. Se genera con notebooks/13_embeddings.ipynb (S6-T6).")
    t = pd.read_csv(ruta, parse_dates=["fecha"]).set_index("fecha")
    t.index.name = "fecha"
    return t


def columnas_vector(tabla: pd.DataFrame) -> list:
    return [c for c in tabla.columns if c.startswith("e") and c[1:].isdigit()]


def nivel_reciente(historial: pd.Series, fecha, ventana: int = VENTANA_NIVEL) -> float:
    """Nivel conocido: media de las horas observadas en las ``ventana`` h que terminan en la última hora observada
    anterior a ``fecha``. ``NaN`` si el historial no tiene ninguna hora observada."""
    fecha = pd.Timestamp(fecha).normalize()
    h = historial[historial.index < fecha].dropna()
    if h.empty:
        return float("nan")
    fin = h.index.max() + pd.Timedelta(hours=1)
    v = h[h.index >= fin - pd.Timedelta(hours=ventana)]
    return float(v.mean())


def matrices_historial(historial: pd.Series, fecha) -> tuple:
    """Días anteriores a ``fecha`` presentes en ``historial``: ``(dias, C, N, completos)``.

    ``C`` (n, 24) demanda horaria (NaN si falta), ``N`` (n,) nivel de cada día (media de las horas observadas en las
    168 h anteriores a su 00:00, NaN si no hay ninguna) y ``completos`` (n,) bool: el día cabe entero en el historial
    y tiene al menos ``MIN_HORAS_DIA`` horas observadas.
    """
    fecha = pd.Timestamp(fecha).normalize()
    h = historial[(historial.index < fecha)]
    h = h[~h.index.duplicated()]
    if h.dropna().empty:
        vacio = pd.DatetimeIndex([])
        return vacio, np.empty((0, HORAS_DIA)), np.empty(0), np.empty(0, bool)
    ini, fin = h.index.min().normalize(), h.index.max()
    idx = pd.date_range(ini, fecha - pd.Timedelta(hours=1), freq="h")
    v = h.reindex(idx).to_numpy(float)
    dias = idx[::HORAS_DIA]
    obs = ~np.isnan(v)
    cs = np.concatenate([[0.0], np.cumsum(np.where(obs, v, 0.0))])
    cn = np.concatenate([[0], np.cumsum(obs)])
    ini_d = np.arange(0, len(v), HORAS_DIA)
    lo = np.maximum(ini_d - VENTANA_NIVEL, 0)
    n_obs = cn[ini_d] - cn[lo]
    N = np.where(n_obs > 0, (cs[ini_d] - cs[lo]) / np.maximum(n_obs, 1), np.nan)
    C = v.reshape(-1, HORAS_DIA)
    completos = (dias + pd.Timedelta(hours=23) <= fin) & (obs.reshape(-1, HORAS_DIA).sum(1) >= MIN_HORAS_DIA)
    return dias, C, N, completos


def vecinos_coseno(zq: np.ndarray, Zc: np.ndarray, k: int) -> tuple:
    """Posiciones y similitudes coseno de los ``k`` vecinos de ``zq`` entre las filas de ``Zc`` (``NearestNeighbors``)."""
    from sklearn.neighbors import NearestNeighbors
    k = min(k, len(Zc))
    nn = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute").fit(Zc)
    dist, pos = nn.kneighbors(np.asarray(zq, float).reshape(1, -1))
    return pos[0], 1.0 - dist[0]


def perfil_analogos(historial: pd.Series, fecha, zq: np.ndarray, vectores: pd.DataFrame, k: int = K_DEFECTO,
                    reescalado: str = "nivel", nivel_consulta: float = None) -> dict:
    """Núcleo del método: análogos de ``fecha`` y su perfil medio de 24 h (bicicletas, sin recortar).

    ``historial``: demanda horaria conocida (solo se leen horas anteriores a ``fecha``); ``zq``: vector del día;
    ``vectores``: tabla de vectores por fecha. Devuelve ``dict`` con ``perfil`` (24,), ``analogos`` (fechas),
    ``similitud``, ``nivel_consulta`` y ``nivel_analogos``. ``ValueError`` si no hay ningún día candidato.
    """
    if reescalado not in ("nivel", "ninguno"):
        raise ValueError("reescalado debe ser 'nivel' o 'ninguno'")
    fecha = pd.Timestamp(fecha).normalize()
    dias, C, N, completos = matrices_historial(historial, fecha)
    limite = pd.Timestamp(CONFIG["fecha_inicio"]).normalize() + pd.Timedelta(days=DIAS_INCOMPLETOS)
    cols = columnas_vector(vectores)
    en_tabla = dias.isin(vectores.index)
    ok = completos & en_tabla & (dias >= limite) & (dias < fecha) & np.isfinite(N) & (N > 0)
    if not ok.any():
        raise ValueError(f"No hay días candidatos anteriores a {fecha.date()} (se necesita historial con demanda de días con vector)")
    pos_c = np.flatnonzero(ok)
    Zc = vectores.loc[dias[pos_c], cols].to_numpy(float)
    vec, sim = vecinos_coseno(zq, Zc, k)
    sel = pos_c[vec]
    nq = nivel_reciente(historial, fecha) if nivel_consulta is None else nivel_consulta
    if reescalado == "nivel" and np.isfinite(nq) and nq > 0:
        perfiles = C[sel] * (nq / N[sel])[:, None]
    else:
        perfiles = C[sel]
    perfil = np.nanmean(perfiles, axis=0)
    if np.isnan(perfil).any():                      # hora sin dato en todos los análogos: media del propio perfil
        perfil = np.where(np.isnan(perfil), np.nanmean(perfil), perfil)
    return {"perfil": np.clip(perfil, 0, None), "analogos": dias[sel], "similitud": sim,
            "nivel_consulta": nq, "nivel_analogos": N[sel]}


# ----------------------------------------------------------------------------------------------- predictor
class PredictorAnalogos(Predictor):
    """Respaldo por días análogos, con la interfaz de ``Predictor`` de ``src/servicio.py``.

    ``representacion``: ``"calendario"`` (mejor en validación, ficha 32) o ``"autoencoder"`` (vectores exportados, con historial). ``k``: 5 a 10.
    ``vectores``: tabla propia de vectores (por defecto los exportados por S6-T6; cubre 2011-01-01 a 2012-12-31, así que
    predecir un día fuera del dataset da ``ValueError``: queda pendiente guardar el autoencoder para transformarlo).
    ``respaldo`` de la salida es ``False``: lo marca ``servicio`` cuando lo usa como respaldo de otro modelo.
    """
    nombre = "analogos"

    def __init__(self, representacion: str = "calendario", k: int = K_DEFECTO, reescalado: str = "nivel",
                 vectores: pd.DataFrame = None, uso: str = "evaluacion"):
        if not 5 <= k <= 10:
            raise ValueError("k debe estar entre 5 y 10 (plan S7-T1)")
        self.representacion, self.k, self.reescalado, self.uso = representacion, k, reescalado, uso
        self.vectores = cargar_vectores(representacion) if vectores is None else vectores

    def _vector(self, fecha: pd.Timestamp) -> np.ndarray:
        if fecha not in self.vectores.index:
            raise ValueError(f"{fecha.date()} no tiene vector del día ({self.representacion}): los vectores exportados cubren "
                             f"{self.vectores.index.min().date()} a {self.vectores.index.max().date()}")
        return self.vectores.loc[fecha, columnas_vector(self.vectores)].to_numpy(float)

    def analogos(self, fecha, pronostico: pd.DataFrame, historial_cnt: pd.Series, feriado: bool = False) -> pd.DataFrame:
        """Los ``k`` análogos de ``fecha``: ``fecha_analogo``, ``similitud`` y ``nivel`` (bicis/h de su semana previa)."""
        r = self._resolver(fecha, pronostico, historial_cnt)
        return pd.DataFrame({"fecha_analogo": r["analogos"], "similitud": r["similitud"], "nivel": r["nivel_analogos"]})

    def _resolver(self, fecha, pronostico, historial_cnt) -> dict:
        fecha = pd.Timestamp(fecha).normalize()
        predict.validar_pronostico(pronostico)
        if not isinstance(historial_cnt.index, pd.DatetimeIndex):
            raise ValueError("el historial debe tener un DatetimeIndex horario")
        if len(historial_cnt) and historial_cnt.index.max() >= fecha:
            raise ValueError("el historial contiene horas del día a pronosticar o posteriores (no se permiten datos del futuro)")
        return perfil_analogos(historial_cnt, fecha, self._vector(fecha), self.vectores, self.k, self.reescalado)

    def predecir_dia(self, fecha, pronostico: pd.DataFrame, historial_cnt: pd.Series, feriado: bool = False) -> pd.DataFrame:
        fecha = pd.Timestamp(fecha).normalize()
        r = self._resolver(fecha, pronostico, historial_cnt)
        horas = fecha + pd.to_timedelta(np.arange(HORAS_DIA), unit="h")
        faltan = sum(historial_cnt.reindex(horas - pd.Timedelta(hours=h)).isna().to_numpy().astype(int)
                     for h in CONFIG["modelo_final"]["horas_lags"])
        return pd.DataFrame({"hr": np.arange(HORAS_DIA), "prediccion": r["perfil"], "lags_faltantes": faltan, "respaldo": False},
                            index=pd.DatetimeIndex(horas, name="fecha_hora"))


# ----------------------------------------------------------------------------------------------- tabla para la app
def tabla_analogos(vectores: pd.DataFrame, cnt: pd.Series, n: int = 5) -> pd.DataFrame:
    """Los ``n`` análogos de cada día de ``vectores`` (solo días anteriores, con historial completo): formato largo con
    ``fecha, rango, fecha_analogo, similitud``. Los primeros días no tienen ``n`` candidatos y salen con menos filas."""
    cols = columnas_vector(vectores)
    filas = []
    for d in vectores.index:
        try:
            r = perfil_analogos(cnt, d, vectores.loc[d, cols].to_numpy(float), vectores, k=n, reescalado="ninguno")
        except ValueError:
            continue
        for j, (a, s) in enumerate(zip(r["analogos"], r["similitud"]), start=1):
            filas.append({"fecha": d.date(), "rango": j, "fecha_analogo": a.date(), "similitud": round(float(s), 4)})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------------------------- evaluación OOF
def vectores_por_fold(representacion: str, X, y, semilla: int = 1, sin_historial: bool = True) -> dict:
    """Vectores de los 731 días para cada fold de ``get_cv(gap=24)``, ajustados SOLO con el train del fold.

    Devuelve ``{k: dict(Z=DataFrame (731, d) estandarizado, dias_val, ultima_train)}``. Para ``autoencoder`` se entrena
    un autoencoder por fold (early stopping con el último 10 % cronológico del train del fold); con
    ``sin_historial=True`` el bloque de historial de 336 h entra en 0 tanto para el día a predecir como para los
    candidatos (escenario sin demanda reciente). El escalado y la estandarización usan solo días de train del fold.
    """
    import torch  # noqa: F401  (import perezoso: este módulo no lo necesita para predecir)
    from src.dl import datos as dd
    from src.dl import embeddings as em
    from src.evaluate import get_cv
    tabla = dd.tabla_horaria()
    dias = em.dias_todos(tabla)
    incompleto = em.es_incompleto(dias, tabla)
    splits = list(get_cv(gap=CONFIG["lgbm"]["gap_con_lags"]).split(X))
    salida = {}
    for k in range(1, len(splits) + 1):
        dias_tr, dias_va = dd.dias_fold(X, y, k)
        dias_fit, dias_es = dd.separar_early_stopping(dias_tr, 0.1)
        esc = dd.EscaladorFold().fit(dias_fit, tabla)
        if representacion == "autoencoder":
            ae = em.entrenar_autoencoder(dias_fit, dias_es, esc, semilla=semilla, tabla=tabla)
            Xa, _ = em.entradas_autoencoder(esc.transform(dias, tabla))
            if sin_historial:
                Xa[:, :dd.VENTANA_HIST] = 0.0
            with torch.no_grad():
                crudo = ae.codificar(Xa).numpy()
        else:
            crudo = em.referencia_calendario(esc, tabla)
        fit = np.isin(dias, dias_tr) & ~incompleto
        Z = em.Estandarizador().fit(crudo[fit]).transform(crudo)
        Zdf = pd.DataFrame(Z, index=dias, columns=[f"e{i:02d}" for i in range(Z.shape[1])])
        salida[k] = {"Z": Zdf, "dias_val": dias_va, "ultima_train": X.index[splits[k - 1][0][-1]]}
    return salida


def oof_analogos(vectores_fold: dict, X, y, nombre: str, k_vecinos: int = K_DEFECTO, nivel: str = "nivel_corte") -> pd.DataFrame:
    """OOF (contrato §3.3) de los análogos con ``vectores_por_fold``.

    ``nivel``: ``"ninguno"`` (perfil medio sin reescalar: el nivel viene de los análogos), ``"nivel_corte"`` (reescalado al
    último nivel conocido: la semana que termina en el último dato de train del fold; es el escenario «sin lags») o
    ``"nivel_reciente"`` (REFERENCIA con demanda conocida hasta las 23 h del día anterior, como el proxy de S6-T6; no es sin lags).
    Los candidatos salen solo del historial permitido por ``nivel`` (train del fold, o todo lo anterior al día).
    """
    from src.dl import datos as dd
    assert nivel in ("ninguno", "nivel_corte", "nivel_reciente")
    cnt = dd.tabla_horaria()["cnt"]
    partes = []
    for kf, d in vectores_fold.items():
        pred = {}
        for dia in d["dias_val"]:
            hist = cnt[cnt.index < dia] if nivel == "nivel_reciente" else cnt[cnt.index <= d["ultima_train"]]
            r = perfil_analogos(hist, dia, d["Z"].loc[dia].to_numpy(float), d["Z"], k_vecinos,
                                "ninguno" if nivel == "ninguno" else "nivel")
            pred[dia] = np.log1p(r["perfil"])
        partes.append(dd.a_oof(pred, d["dias_val"], kf, X, y, nombre))
    return pd.concat(partes, ignore_index=True)


def bootstrap_dif(oof_a: pd.DataFrame, oof_b: pd.DataFrame, n_rep: int = 2000, semilla: int = 42) -> tuple:
    """Diferencia de RMSLE global ``a - b`` remuestreando días (misma lógica que el notebook 11).

    Devuelve ``(puntual, lo, hi, p_a_mejor)``: IC95 percentil y fracción de réplicas con ``a`` mejor (diferencia < 0).
    """
    a = oof_a.set_index("fecha_hora").sort_index()
    b = oof_b.set_index("fecha_hora").sort_index()
    assert (a.index == b.index).all()
    ea = (np.log1p(a["y_true"]) - np.log1p(a["pred"].clip(lower=0))) ** 2
    eb = (np.log1p(b["y_true"]) - np.log1p(b["pred"].clip(lower=0))) ** 2
    dias = a.index.normalize()
    sa, sb, n = ea.groupby(dias).sum().to_numpy(), eb.groupby(dias).sum().to_numpy(), ea.groupby(dias).size().to_numpy()
    idx = np.random.default_rng(semilla).integers(0, len(n), size=(n_rep, len(n)))
    nn = n[idx].sum(1)
    dif = np.sqrt(sa[idx].sum(1) / nn) - np.sqrt(sb[idx].sum(1) / nn)
    puntual = np.sqrt(sa.sum() / n.sum()) - np.sqrt(sb.sum() / n.sum())
    lo, hi = np.percentile(dif, [2.5, 97.5])
    return float(puntual), float(lo), float(hi), float((dif < 0).mean())
