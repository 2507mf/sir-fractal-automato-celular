"""
Experimentos do artigo. Salva tudo em codigos/resultados/.

    python codigos/experimentos.py            # completo (alguns minutos)
    python codigos/experimentos.py --rapido   # teste rápido

E1  tamanho final da epidemia contra a transmissibilidade T, para tau = 1, 2, 4,
    comparado com o SIR de campo médio (R0 = 8T)
E2  limiar epidêmico T_c pela travessia: a epidemia entra pela borda esquerda;
    P(chegar à borda direita) para L = 64, 128, 256
E3  dimensão fractal (contagem de caixas e massa-raio) da área atingida, contra T
E4  curva epidêmica I(t) do autômato contra a EDO do SIR
"""
import csv
import json
import os
import sys
import time

import numpy as np

from modelo import (R, simular, p_para_T, R0_campo_medio,
                    tamanho_final_campo_medio, sir_edo)
from fractal import dimensao_caixas, massa_raio, contagem_caixas

RAPIDO = "--rapido" in sys.argv
AQUI = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(AQUI, "resultados")
os.makedirs(OUT, exist_ok=True)
SEMENTE_GERAL = 20261211
T_C_LITERATURA = 0.25036834   # ligação, rede quadrada com vizinhos de 1ª e 2ª ordem


def salvar_csv(nome, cabecalho, linhas):
    with open(os.path.join(OUT, nome), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cabecalho)
        w.writerows(linhas)


def toca_borda(mascara):
    return bool(mascara[0].any() or mascara[-1].any()
                or mascara[:, 0].any() or mascara[:, -1].any())


def e1_tamanho_final():
    L = 128 if RAPIDO else 256
    reps = 20 if RAPIDO else 150
    Ts = np.round(np.arange(0.05, 0.801, 0.025), 4)
    linhas = []
    ss = np.random.SeedSequence(SEMENTE_GERAL + 1)
    for tau in (1, 2, 4):
        for T in Ts:
            p = p_para_T(T, tau)
            filhos = ss.spawn(reps)
            ataque, borda = [], []
            for g in filhos:
                m = simular(L, p, tau, rng=np.random.default_rng(g))["estado"] == R
                ataque.append(m.mean())
                borda.append(toca_borda(m))
            ataque = np.array(ataque)
            linhas.append([tau, T, p, L, reps, ataque.mean(),
                           ataque.std(ddof=1) / np.sqrt(reps), np.mean(borda),
                           tamanho_final_campo_medio(R0_campo_medio(T))])
        print(f"  E1 tau={tau} ok")
    salvar_csv("e1_tamanho_final.csv",
               ["tau", "T", "p", "L", "replicas", "ataque_medio", "ataque_ep",
                "frac_toca_borda", "campo_medio_r_inf"], linhas)


def e2_travessia():
    Ls = (32, 64, 128) if RAPIDO else (64, 128, 256)
    reps = 60 if RAPIDO else 400
    Ts = np.round(np.arange(0.22, 0.2801, 0.005), 4)
    linhas = []
    ss = np.random.SeedSequence(SEMENTE_GERAL + 2)
    for L in Ls:
        for T in Ts:
            filhos = ss.spawn(reps)
            atravessa = 0
            for g in filhos:
                m = simular(L, T, 1, rng=np.random.default_rng(g),
                            semente="esquerda")["estado"] == R
                atravessa += m[:, -1].any()
            linhas.append([L, T, reps, atravessa / reps])
        print(f"  E2 L={L} ok")
    salvar_csv("e2_travessia.csv", ["L", "T", "replicas", "P_atravessa"], linhas)

    # ponto de cruzamento entre as curvas de L sucessivos (interpolação linear)
    dados = {L: np.array([r[3] for r in linhas if r[0] == L]) for L in Ls}
    cruz = []
    for a, b in zip(Ls[:-1], Ls[1:]):
        d = dados[b] - dados[a]
        k = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]
        if len(k):
            k = k[len(k) // 2]
            t = Ts[k] - d[k] * (Ts[k + 1] - Ts[k]) / (d[k + 1] - d[k])
            cruz.append(float(t))
    return cruz


def e3_dimensao():
    L = 256 if RAPIDO else 1024
    reps = 6 if RAPIDO else 30
    Ts = [0.24, T_C_LITERATURA, 0.26, 0.27, 0.28, 0.30, 0.33, 0.36, 0.40, 0.50]
    linhas = []
    perfis = {}
    ss = np.random.SeedSequence(SEMENTE_GERAL + 3)
    raios = np.unique(np.round(np.geomspace(4, L / 2, 18))).astype(int)
    for T in Ts:
        Ds, Dm, tam = [], [], []
        Ns, Ms = [], []
        tentativas = 0
        gerador = iter(ss.spawn(100_000))
        # condição: só contam surtos grandes (a mancha alcança raio >= L/4);
        # surtos que morrem logo não têm estrutura para medir
        while len(Ds) < reps and tentativas < 4000:
            tentativas += 1
            m = simular(L, T, 1, rng=np.random.default_rng(next(gerador)))[
                "estado"] == R
            ii, jj = np.nonzero(m)
            if np.hypot(ii - L // 2, jj - L // 2).max() < L / 4:
                continue
            D, _, s, n = dimensao_caixas(m, s_min=2, s_max=L // 16)
            M = massa_raio(m, (L // 2, L // 2), raios)
            sel = (raios >= 8) & (raios <= L / 4)
            inc = np.polyfit(np.log(raios[sel]), np.log(M[sel]), 1)[0]
            Ds.append(D); Dm.append(inc); tam.append(m.sum())
            Ns.append(n); Ms.append(M)
        Ds, Dm = np.array(Ds), np.array(Dm)
        linhas.append([T, L, len(Ds), tentativas, Ds.mean(),
                       Ds.std(ddof=1) / np.sqrt(len(Ds)), Dm.mean(),
                       Dm.std(ddof=1) / np.sqrt(len(Dm)), np.mean(tam)])
        perfis[f"{T:.4f}"] = {"s": s.tolist(),
                              "N_medio": np.mean(Ns, axis=0).tolist(),
                              "r": raios.tolist(),
                              "M_medio": np.mean(Ms, axis=0).tolist()}
        print(f"  E3 T={T:.4f}: D_caixas={Ds.mean():.3f} "
              f"D_massa={Dm.mean():.3f} ({len(Ds)}/{tentativas})")
    salvar_csv("e3_dimensao.csv",
               ["T", "L", "surtos_grandes", "tentativas", "D_caixas",
                "D_caixas_ep", "D_massa_raio", "D_massa_raio_ep",
                "tamanho_medio"], linhas)
    with open(os.path.join(OUT, "e3_perfis.json"), "w") as f:
        json.dump(perfis, f)


def e4_curva():
    L = 256 if RAPIDO else 512
    T, tau = 0.5, 4
    p = p_para_T(T, tau)
    reps = 5 if RAPIDO else 20
    ss = np.random.SeedSequence(SEMENTE_GERAL + 4)
    series = []
    for g in ss.spawn(reps * 5):
        r = simular(L, p, tau, rng=np.random.default_rng(g), guardar_serie=True)
        if (r["estado"] == R).mean() > 0.5:       # só surtos que decolaram
            series.append(r["serie"][:, 1] / L ** 2)
        if len(series) == reps:
            break
    n = max(len(s) for s in series)
    M = np.zeros((len(series), n))
    for k, s in enumerate(series):
        M[k, :len(s)] = s
    I_ca = M.mean(0)
    t_edo, y = sir_edo(R0_campo_medio(T), 1 / tau, L * L, 1, n, dt=0.05)
    passo = int(round(1 / 0.05))
    I_edo = y[::passo, 1][:n] / L ** 2
    salvar_csv("e4_curva.csv", ["t", "I_automato", "I_edo"],
               [[t, a, b] for t, a, b in zip(range(n), I_ca, I_edo)])
    return {"T": T, "tau": tau, "p": p, "L": L, "replicas": len(series),
            "pico_automato": float(I_ca.max()), "t_pico_automato": int(I_ca.argmax()),
            "pico_edo": float(I_edo.max()), "t_pico_edo": int(I_edo.argmax()),
            "duracao_automato": int(n)}


if __name__ == "__main__":
    t0 = time.time()
    print("E1"); e1_tamanho_final()
    print("E2"); cruz = e2_travessia()
    print("   cruzamentos:", cruz)
    print("E3"); e3_dimensao()
    print("E4"); info4 = e4_curva()
    print("  ", info4)
    with open(os.path.join(OUT, "parametros.json"), "w") as f:
        json.dump({"semente": SEMENTE_GERAL, "rapido": RAPIDO,
                   "T_c_literatura": T_C_LITERATURA,
                   "T_c_cruzamentos": cruz,
                   "T_c_estimado": float(np.mean(cruz)) if cruz else None,
                   "e4": info4,
                   "tempo_s": time.time() - t0}, f, indent=2)
    print(f"pronto em {time.time() - t0:.0f} s")
