"""Arquitecturas de redes para el pronóstico del día siguiente (plan de la Parte II, S6-T2 y S6-T3).

``GRUDemanda`` recibe un lote de ``src.dl.datos.muestras`` y devuelve ``(n, 24)`` en escala ``log1p``:
  - embeddings de entidad para cada categórica de ``fut_cat`` (dimensión ``min(8, (card + 1) // 2)``), concatenados con
    ``fut_num`` -> un vector por cada hora futura;
  - codificador GRU (1 capa) del historial ``(n, 336, 2)`` -> estado oculto ``h`` (embedding del día);
  - decodificador: para cada hora, MLP sobre ``[h, vector de la hora]`` -> un valor.
Con ``usar_historial=False`` se omite el codificador y ``h`` es un vector aprendido (el mismo para todos los días),
para medir cuánto aporta la secuencia.

``TCNDemanda`` (S6-T3) tiene la misma interfaz, los mismos embeddings, el mismo vector por hora y la misma cabeza; solo
cambia el codificador del historial: convoluciones 1D causales dilatadas (ver la clase).
"""
import torch
from torch import nn

from src.dl.datos import CARDINALIDADES, CATEGORICAS, HORAS_DIA, NUMERICAS


def dim_embedding(cardinalidad: int) -> int:
    """Dimensión del embedding de una categórica: ``min(8, (card + 1) // 2)``."""
    return min(8, (cardinalidad + 1) // 2)


def perdida_enmascarada(pred: torch.Tensor, y: torch.Tensor, mascara: torch.Tensor) -> torch.Tensor:
    """MSE promedio solo sobre las horas con ``mascara`` = 1 (las horas sin dato no aportan al gradiente)."""
    m = mascara.to(pred.dtype)
    return (m * (pred - y) ** 2).sum() / m.sum().clamp_min(1.0)


class _ComunDemanda:
    """Métodos compartidos por ``GRUDemanda`` y ``TCNDemanda`` (vector por hora, cabeza de 24 salidas, embeddings)."""

    def vector_hora(self, fut_num: torch.Tensor, fut_cat: torch.Tensor) -> torch.Tensor:
        """Concatena los embeddings de las categóricas con el clima numérico: ``(n, 24, dim_hora)``."""
        emb = [self.embeddings[c](fut_cat[..., CATEGORICAS.index(c)]) for c in self.usadas]
        return torch.cat(emb + [fut_num], dim=-1)

    def forward(self, hist, fut_num, fut_cat) -> torch.Tensor:
        h = self.embedding_dia(hist)
        v = self.vector_hora(fut_num, fut_cat)
        z = torch.cat([h.unsqueeze(1).expand(-1, HORAS_DIA, -1), v], dim=-1)
        return self.cabeza(z).squeeze(-1)

    def pesos_embeddings(self) -> dict:
        """Matrices de los embeddings de entidad ``{categórica: tensor (card, dim)}`` (copias, sin gradiente)."""
        return {c: e.weight.detach().clone() for c, e in self.embeddings.items()}


class GRUDemanda(_ComunDemanda, nn.Module):
    """GRU codificadora del historial + embeddings de entidad + MLP por hora. Salida ``(n, 24)`` en ``log1p``.

    Parámetros: ``hidden`` (tamaño del estado GRU), ``dropout_entrada`` (sobre el historial), ``dim_cabeza`` (ancho del
    MLP), ``dropout_cabeza``, ``usar_historial`` y ``sesgo_inicial`` (valor inicial del sesgo de salida; se pasa la
    media de ``y`` de los días de ajuste para que la red parta cerca de la escala del objetivo) y
    ``excluir_categoricas`` (categóricas de ``fut_cat`` que no entran a la red; por defecto ninguna). En el
    protocolo se excluye ``yr``: en el fold 3 la validación empieza en 2012-01-01 y el año 1 nunca se vio en el
    entrenamiento, así que su embedding queda sin entrenar y sesga la predicción (ficha 27).
    """

    def __init__(self, hidden: int = 64, dropout_entrada: float = 0.1, dim_cabeza: int = 64,
                 dropout_cabeza: float = 0.1, usar_historial: bool = True, sesgo_inicial: float = 0.0,
                 excluir_categoricas=()):
        super().__init__()
        self.hidden, self.usar_historial = hidden, usar_historial
        assert set(excluir_categoricas) <= set(CATEGORICAS), "categórica desconocida en excluir_categoricas"
        self.usadas = [c for c in CATEGORICAS if c not in set(excluir_categoricas)]
        self.embeddings = nn.ModuleDict({c: nn.Embedding(CARDINALIDADES[c], dim_embedding(CARDINALIDADES[c]))
                                         for c in self.usadas})
        self.dim_hora = sum(dim_embedding(CARDINALIDADES[c]) for c in self.usadas) + len(NUMERICAS)
        if usar_historial:
            self.entrada = nn.Dropout(dropout_entrada)
            self.gru = nn.GRU(input_size=2, hidden_size=hidden, num_layers=1, batch_first=True)
        else:
            self.h0 = nn.Parameter(torch.zeros(hidden))
        self.cabeza = nn.Sequential(nn.Linear(hidden + self.dim_hora, dim_cabeza), nn.ReLU(),
                                    nn.Dropout(dropout_cabeza), nn.Linear(dim_cabeza, 1))
        nn.init.constant_(self.cabeza[-1].bias, float(sesgo_inicial))

    def embedding_dia(self, hist: torch.Tensor) -> torch.Tensor:
        """Estado oculto ``h`` ``(n, hidden)``: resumen del historial de cada día (embedding del día para S6-T6)."""
        if not self.usar_historial:
            return self.h0.unsqueeze(0).expand(hist.shape[0], -1)
        _, h = self.gru(self.entrada(hist))
        return h[-1]


class _CausalConv1d(nn.Module):
    """Convolución 1D causal dilatada: relleno de ceros solo a la izquierda, así la salida en ``t`` no depende de ``t' > t``."""

    def __init__(self, entrada: int, salida: int, kernel: int, dilatacion: int):
        super().__init__()
        self.relleno = (kernel - 1) * dilatacion
        self.conv = nn.Conv1d(entrada, salida, kernel, dilation=dilatacion)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(nn.functional.pad(x, (self.relleno, 0)))


class _BloqueTCN(nn.Module):
    """Bloque residual: (conv causal dilatada -> ReLU -> dropout) x 2, más la entrada (atajo identidad)."""

    def __init__(self, canales: int, kernel: int, dilatacion: int, dropout: float):
        super().__init__()
        self.red = nn.Sequential(_CausalConv1d(canales, canales, kernel, dilatacion), nn.ReLU(), nn.Dropout(dropout),
                                 _CausalConv1d(canales, canales, kernel, dilatacion), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.red(x)


class TCNDemanda(_ComunDemanda, nn.Module):
    """TCN (CNN 1D causal) codificadora del historial + embeddings de entidad + MLP por hora. Salida ``(n, 24)`` en ``log1p``.

    Misma interfaz que ``GRUDemanda`` (``embedding_dia``, ``pesos_embeddings``, ``excluir_categoricas``, ``sesgo_inicial``).
    Codificador del historial ``(n, 336, 2)``: dropout de entrada, convolución 1x1 a ``canales`` canales, bloques
    residuales con convoluciones causales de kernel ``kernel`` y dilataciones ``dilataciones`` (por defecto 1, 2, 4, 8,
    16, 32, 64), cada bloque con dos convoluciones. El campo receptivo es ``1 + 2 (kernel - 1) sum(dilataciones)`` = 509 h
    (>= 336, así el último paso ve toda la ventana). El resumen del día ``h`` concatena el último paso temporal
    (``canales``) con el promedio global sobre las 336 h (``canales``): ``hidden = 2 * canales`` (64 con 32 canales).
    """

    def __init__(self, hidden: int = 64, dropout_entrada: float = 0.1, dim_cabeza: int = 64, dropout_cabeza: float = 0.1,
                 usar_historial: bool = True, sesgo_inicial: float = 0.0, excluir_categoricas=(), canales: int = 32,
                 kernel: int = 3, dilataciones=(1, 2, 4, 8, 16, 32, 64), dropout_bloque: float = 0.1):
        super().__init__()
        assert usar_historial, "TCNDemanda siempre usa el historial"
        assert hidden == 2 * canales, "h = [último paso, promedio global]: hidden debe ser 2 * canales"
        assert set(excluir_categoricas) <= set(CATEGORICAS), "categórica desconocida en excluir_categoricas"
        self.hidden, self.usar_historial, self.kernel, self.dilataciones = hidden, True, kernel, tuple(dilataciones)
        self.usadas = [c for c in CATEGORICAS if c not in set(excluir_categoricas)]
        self.embeddings = nn.ModuleDict({c: nn.Embedding(CARDINALIDADES[c], dim_embedding(CARDINALIDADES[c]))
                                         for c in self.usadas})
        self.dim_hora = sum(dim_embedding(CARDINALIDADES[c]) for c in self.usadas) + len(NUMERICAS)
        self.entrada = nn.Dropout(dropout_entrada)
        self.proyeccion = nn.Conv1d(2, canales, 1)
        self.bloques = nn.Sequential(*[_BloqueTCN(canales, kernel, d, dropout_bloque) for d in self.dilataciones])
        self.cabeza = nn.Sequential(nn.Linear(hidden + self.dim_hora, dim_cabeza), nn.ReLU(),
                                    nn.Dropout(dropout_cabeza), nn.Linear(dim_cabeza, 1))
        nn.init.constant_(self.cabeza[-1].bias, float(sesgo_inicial))

    @property
    def campo_receptivo(self) -> int:
        """Horas del historial que alcanza a ver el último paso: ``1 + 2 (kernel - 1) sum(dilataciones)``."""
        return 1 + 2 * (self.kernel - 1) * sum(self.dilataciones)

    def secuencia(self, hist: torch.Tensor) -> torch.Tensor:
        """Mapa de características causal ``(n, canales, 336)``: la columna ``t`` solo depende de ``hist[:, :t + 1]``."""
        return self.bloques(self.proyeccion(self.entrada(hist).transpose(1, 2)))

    def embedding_dia(self, hist: torch.Tensor) -> torch.Tensor:
        """Resumen ``h`` ``(n, hidden)`` del historial: ``[último paso, promedio global]`` (embedding del día para S6-T6)."""
        z = self.secuencia(hist)
        return torch.cat([z[..., -1], z.mean(dim=-1)], dim=-1)
