"""
Verificações rápidas (< 30 s) de que o código faz o que o artigo diz.
Rode: python codigos/verificacoes.py
"""
import numpy as np

from modelo import (S, I, R, simular, p_para_T, T_de_p,
                    tamanho_final_campo_medio, sir_edo)
from fractal import dimensao_caixas, regra90, massa_raio

ok = 0


def confere(cond, msg):
    global ok
    assert cond, "FALHOU: " + msg
    ok += 1
    print(f"[ok] {msg}")


# 1. p = 0: só o caso índice adoece
r = simular(65, 0.0, tau=3, rng=1)
confere((r["estado"] == R).sum() == 1 and r["passos"] == 3,
        "p = 0 -> só o caso índice, recuperado após tau = 3 passos")

# 2. p = 1: a epidemia cobre a grade toda, em L/2 passos (vizinhança de Moore)
r = simular(65, 1.0, tau=1, rng=1)
confere((r["estado"] == R).all(), "p = 1 -> todas as células recuperadas")
confere(r["t_infeccao"].max() == 32,
        "p = 1 -> frente anda 1 célula/passo (distância de Chebyshev 32)")

# 3. nenhum infectado sobra no fim e nenhuma célula volta a S
r = simular(128, 0.3, tau=2, rng=7)
confere(not (r["estado"] == I).any(), "fim da epidemia: nenhum infectado")
confere(((r["t_infeccao"] >= 0) == (r["estado"] == R)).all(),
        "toda célula com tempo de infecção está em R, e só ela")

# 4. regra 1 - (1 - p)^k testada no próprio simulador: grade 3x3 com a
#    coluna da esquerda infectada. Após 1 passo, a célula do meio (k = 3
#    vizinhos infectados) adoece com prob. 1-(1-p)^3 e a de cima no meio
#    (k = 2) com prob. 1-(1-p)^2.
p, n = 0.2, 20_000
meio = cima = 0
for s in range(n):
    e = simular(3, p, 1, rng=s, semente="esquerda", max_passos=1)["estado"]
    meio += e[1, 1] == I
    cima += e[0, 1] == I
for obs, k in [(meio / n, 3), (cima / n, 2)]:
    esp = 1 - (1 - p) ** k
    confere(abs(obs - esp) < 0.012,
            f"k = {k}: simulado {obs:.4f} vs 1-(1-p)^k = {esp:.4f}")

# 5. após 1 passo a partir do centro, nº de novos casos ~ Binomial(8, p)
p = 0.3
novos = np.mean([(simular(3, p, 1, rng=s, max_passos=1)["estado"] == I).sum()
                 for s in range(4000)])
confere(abs(novos - 8 * p) < 0.08,
        f"1º passo: média de novos casos {novos:.3f} vs 8p = {8*p:.3f}")

# 6. conversão T <-> p
confere(abs(T_de_p(p_para_T(0.25, 4), 4) - 0.25) < 1e-12,
        "T(p(T)) = T para tau = 4")

# 7. tamanho final de campo médio: R0 = 2 -> r = 0,7968
confere(abs(tamanho_final_campo_medio(2.0) - 0.796812) < 1e-5,
        "tamanho final do SIR com R0 = 2 é 0,7968 (Keeling & Rohani)")

# 8. a EDO conserva a população e chega ao mesmo tamanho final
t, y = sir_edo(2.0, 1.0, 1_000_000, 10, 60)
confere(np.allclose(y.sum(1), 1_000_000) and
        abs(y[-1, 2] / 1e6 - 0.7968) < 0.002, "EDO SIR: conserva N e r_inf")

# 9. estimador de dimensão: Sierpinski (Regra 90), quadrado cheio e reta
D, *_ = dimensao_caixas(regra90(1024), s_min=2, s_max=128)
confere(abs(D - np.log(3) / np.log(2)) < 0.03,
        f"Regra 90 (Sierpinski): D = {D:.3f} vs log3/log2 = 1,585")
D, *_ = dimensao_caixas(np.ones((512, 512), bool))
confere(abs(D - 2) < 1e-9, "quadrado cheio: D = 2")
lin = np.zeros((512, 512), bool); lin[100, :] = True
D, *_ = dimensao_caixas(lin)
confere(abs(D - 1) < 1e-9, "reta: D = 1")

# 10. massa-raio de um disco cheio cresce como r^2
disco = np.hypot(*np.mgrid[-200:201, -200:201]) <= 200
M = massa_raio(disco, (200, 200), np.array([10, 20, 40, 80, 160]))
inc = np.polyfit(np.log([10, 20, 40, 80, 160]), np.log(M), 1)[0]
confere(abs(inc - 2) < 0.02, f"massa-raio do disco: inclinação {inc:.3f} ~ 2")

print(f"\n{ok} verificações passaram.")
