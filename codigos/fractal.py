"""
Medidas de dimensão (Schiff, 2008, cap. 1, seção "Dimension").

Dimensão de similaridade: um objeto feito de N cópias de si mesmo, cada uma
reduzida pelo fator r, tem D = log N / log(1/r). O triângulo de Sierpinski
(3 cópias com metade do tamanho) tem D = log 3 / log 2 = 1,585.

Para padrões que não são exatamente autossimilares (como a mancha de uma
epidemia) usamos duas estimativas da mesma ideia:

* contagem de caixas (box-counting / dimensão de Kolmogorov): cobrimos a
  grade com caixas de lado s e contamos quantas, N(s), têm alguma célula
  atingida. Se N(s) ~ s^(-D), D é a inclinação de log N(s) contra log(1/s).
* massa-raio: M(r), o número de células atingidas a até r do caso índice,
  cresce como r^D.

Também está aqui a Regra 90 da aula de Princeton (COS 126, P4), que desenha o
triângulo de Sierpinski e serve para validar o estimador.
"""
from __future__ import annotations

import numpy as np


def contagem_caixas(mascara: np.ndarray, tamanhos=None):
    """N(s) para caixas de lado s (potências de 2). mascara: matriz booleana."""
    mascara = np.asarray(mascara, dtype=bool)
    H, W = mascara.shape
    lado = 1 << int(np.ceil(np.log2(max(H, W))))
    m = np.zeros((lado, lado), dtype=bool)
    m[:H, :W] = mascara
    if tamanhos is None:
        tamanhos = [1 << k for k in range(int(np.log2(lado)) + 1)]
    contagens = []
    for s in tamanhos:
        blocos = m.reshape(lado // s, s, lado // s, s).any(axis=(1, 3))
        contagens.append(int(blocos.sum()))
    return np.array(tamanhos), np.array(contagens)


def ajuste_loglog(x, y):
    """Inclinação e erro-padrão de log y contra log x (mínimos quadrados)."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, res, *_ = np.linalg.lstsq(A, ly, rcond=None)
    n = len(lx)
    if n > 2:
        s2 = float(np.sum((ly - A @ coef) ** 2) / (n - 2))
        ep = np.sqrt(s2 / np.sum((lx - lx.mean()) ** 2))
    else:
        ep = np.nan
    return float(coef[0]), float(ep)


def dimensao_caixas(mascara, s_min=2, s_max=None):
    """Dimensão de contagem de caixas ajustada entre s_min e s_max."""
    s, n = contagem_caixas(mascara)
    if s_max is None:
        s_max = s.max() // 8
    sel = (s >= s_min) & (s <= s_max) & (n > 0)
    inc, ep = ajuste_loglog(s[sel], n[sel])
    return -inc, ep, s, n


def massa_raio(mascara, centro, raios):
    """M(r): células atingidas dentro do disco de raio r em torno do centro."""
    ii, jj = np.nonzero(mascara)
    d = np.hypot(ii - centro[0], jj - centro[1])
    d.sort()
    return np.searchsorted(d, raios, side="right")


def regra90(n_passos: int) -> np.ndarray:
    """Autômato elementar Regra 90 a partir de uma única célula viva.
    Cada célula vira o XOR dos dois vizinhos (aula P4 de Princeton).
    Linhas = tempo. O desenho é o triângulo de Sierpinski."""
    largura = 2 * n_passos + 1
    linha = np.zeros(largura, dtype=bool)
    linha[n_passos] = True
    hist = np.zeros((n_passos, largura), dtype=bool)
    for t in range(n_passos):
        hist[t] = linha
        linha = np.roll(linha, 1) ^ np.roll(linha, -1)
    return hist
