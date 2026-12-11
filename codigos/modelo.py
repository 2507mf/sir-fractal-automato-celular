"""
Autômato celular SIR estocástico em grade 2D (vizinhança de Moore).

Estados de cada célula:
    0 = S (suscetível)   1 = I (infectado)   2 = R (recuperado/removido)

Regra de transição (síncrona, t -> t+1):
    1. Uma célula S com k vizinhos I (entre os 8 de Moore) torna-se I com
       probabilidade 1 - (1 - p)^k. Isso equivale a cada vizinho infectado
       tentar o contágio de forma independente, com probabilidade p.
    2. Uma célula I fica infecciosa por exatamente tau passos e depois vira R.
    3. R é permanente (imunidade vitalícia, como no SIR do cap. 1 de
       Keeling & Rohani, 2008).

A transmissibilidade por par de vizinhos é T = 1 - (1 - p)^tau: é a chance de
um infectado contaminar um vizinho suscetível durante todo o período
infeccioso. Com tau = 1 o modelo é exatamente percolação de ligações na rede
quadrada com vizinhos de 1ª e 2ª ordem (Grassberger, 1983).

Implementação: em vez de varrer as N x N células a cada passo, só as células
infectadas (a "frente") são visitadas. O resultado é o mesmo da varredura
completa, mas o custo por passo é proporcional ao tamanho da frente. É a
mesma ideia da "janela local" da aula P4 de Princeton (COS 126), levada ao
extremo: só há trabalho onde há infecção.
"""
from __future__ import annotations

import numpy as np

S, I, R = 0, 1, 2

# Vizinhança de Moore: os 8 deslocamentos (di, dj)
MOORE = np.array([(-1, -1), (-1, 0), (-1, 1),
                  (0, -1),           (0, 1),
                  (1, -1),  (1, 0),  (1, 1)], dtype=np.int64)


def p_para_T(T: float, tau: int) -> float:
    """Probabilidade por passo p que dá transmissibilidade T em tau passos."""
    return 1.0 - (1.0 - T) ** (1.0 / tau)


def T_de_p(p: float, tau: int) -> float:
    return 1.0 - (1.0 - p) ** tau


def simular(L: int, p: float, tau: int = 1, rng=None, semente="centro",
            max_passos: int | None = None, guardar_serie: bool = False):
    """Roda uma epidemia até acabarem os infectados.

    L        lado da grade (bordas abertas: fora da grade não há ninguém)
    p        probabilidade de contágio por vizinho infectado, por passo
    tau      duração do período infeccioso, em passos
    semente  "centro" (um caso índice no meio) ou "esquerda" (coluna inteira
             da borda esquerda infectada: uma epidemia que entra pela lateral)

    Devolve um dicionário com:
        estado      grade final (S/R)
        t_infeccao  passo em que cada célula foi infectada (-1 se nunca)
        passos      duração da epidemia
        serie       (se pedida) contagens S, I, R a cada passo
    """
    rng = np.random.default_rng(rng)
    estado = np.zeros((L, L), dtype=np.int8)
    t_inf = np.full((L, L), -1, dtype=np.int32)

    if semente == "centro":
        ii = np.array([L // 2]); jj = np.array([L // 2])
    elif semente == "esquerda":
        ii = np.arange(L); jj = np.zeros(L, dtype=np.int64)
    else:
        raise ValueError(semente)

    estado[ii, jj] = I
    t_inf[ii, jj] = 0
    idade = np.zeros(len(ii), dtype=np.int64)       # passos já infecciosos
    n_R = 0
    serie = [(L * L - len(ii), len(ii), 0)] if guardar_serie else None

    t = 0
    while len(ii) > 0:
        if max_passos is not None and t >= max_passos:
            break
        # --- 1) contágio: cada infectado tenta cada vizinho suscetível ---
        ni = (ii[:, None] + MOORE[:, 0][None, :]).ravel()
        nj = (jj[:, None] + MOORE[:, 1][None, :]).ravel()
        dentro = (ni >= 0) & (ni < L) & (nj >= 0) & (nj < L)
        ni, nj = ni[dentro], nj[dentro]
        alvo_S = estado[ni, nj] == S
        ni, nj = ni[alvo_S], nj[alvo_S]
        sucesso = rng.random(len(ni)) < p
        novos = np.unique(ni[sucesso] * L + nj[sucesso])   # sem duplicatas
        ni_new, nj_new = novos // L, novos % L

        # --- 2) recuperação: quem completou tau passos vira R ---
        idade += 1
        sai = idade >= tau
        estado[ii[sai], jj[sai]] = R
        n_R += int(sai.sum())
        ii, jj, idade = ii[~sai], jj[~sai], idade[~sai]

        # --- 3) atualização síncrona: novos infectados entram agora ---
        estado[ni_new, nj_new] = I
        t += 1
        t_inf[ni_new, nj_new] = t
        ii = np.concatenate([ii, ni_new])
        jj = np.concatenate([jj, nj_new])
        idade = np.concatenate([idade, np.zeros(len(ni_new), dtype=np.int64)])

        if guardar_serie:
            n_I = len(ii)
            serie.append((L * L - n_I - n_R, n_I, n_R))

    out = {"estado": estado, "t_infeccao": t_inf, "passos": t}
    if guardar_serie:
        out["serie"] = np.array(serie)
    return out


# ---------------------------------------------------------------------------
# Modelo de campo médio (EDO do SIR, cap. 1 de Keeling & Rohani)
# ---------------------------------------------------------------------------
Z_MOORE = 8


def R0_campo_medio(T: float, z: int = Z_MOORE) -> float:
    """Número básico de reprodução se cada um dos z vizinhos fosse
    suscetível e a população estivesse bem misturada: R0 = z * T."""
    return z * T


def tamanho_final_campo_medio(R0: float, tol: float = 1e-12) -> float:
    """Fração atingida r_inf, solução de r = 1 - exp(-R0 r)
    (equação do tamanho final do SIR; Keeling & Rohani, 2008, cap. 1)."""
    if R0 <= 1.0:
        return 0.0
    r = 0.999
    for _ in range(10_000):
        r_novo = 1.0 - np.exp(-R0 * r)
        if abs(r_novo - r) < tol:
            break
        r = r_novo
    return float(r)


def sir_edo(R0: float, gamma: float, N: int, I0: int, t_max: float,
            dt: float = 0.01):
    """Integra dS/dt = -beta S I / N, dI/dt = beta S I / N - gamma I
    (RK4). Devolve tempos e (S, I, R)."""
    beta = R0 * gamma
    n = int(t_max / dt) + 1
    y = np.array([N - I0, I0, 0.0], dtype=float)
    out = np.empty((n, 3)); out[0] = y

    def f(y):
        s, i, _ = y
        inf = beta * s * i / N
        return np.array([-inf, inf - gamma * i, gamma * i])

    for k in range(1, n):
        k1 = f(y); k2 = f(y + dt / 2 * k1)
        k3 = f(y + dt / 2 * k2); k4 = f(y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[k] = y
    return np.arange(n) * dt, out
