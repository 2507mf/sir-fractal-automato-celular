"""
Gera as figuras do artigo a partir de codigos/resultados/.
Rode depois de experimentos.py:  python codigos/figuras.py
"""
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from modelo import R, simular, p_para_T
from fractal import contagem_caixas, dimensao_caixas, regra90

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(AQUI, "resultados")
FIG = os.path.join(RES, "figuras")
os.makedirs(FIG, exist_ok=True)

# paleta (categórica em ordem fixa; tinta de texto neutra)
AZUL, LARANJA, VERDE_AGUA = "#257de0", "#f47230", "#00b894"
TINTA, TINTA2, GRADE, EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
T_C = 0.25036834
D_PERC = 91 / 48

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": EIXO, "axes.labelcolor": TINTA, "xtick.color": TINTA2,
    "ytick.color": TINTA2, "axes.grid": True, "grid.color": GRADE,
    "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "legend.frameon": False, "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
})


from matplotlib.ticker import FuncFormatter, LogFormatterMathtext


def virgula(x):
    """número com vírgula decimal (padrão brasileiro)"""
    return str(x).replace(".", ",")


def eixos_virgula(ax):
    fmt = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    if ax.get_xscale() == "linear":
        ax.xaxis.set_major_formatter(fmt)
    if ax.get_yscale() == "linear":
        ax.yaxis.set_major_formatter(fmt)


def ler(nome):
    with open(os.path.join(RES, nome)) as f:
        return list(csv.DictReader(f))


def rotulo(ax, letra):
    ax.text(-0.14, 1.04, letra, transform=ax.transAxes, fontsize=10,
            fontweight="bold", color=TINTA, va="bottom")


# ---------------------------------------------------------------- Figura 1
def figura1():
    L = 512
    casos = [(0.24, "abaixo do limiar"), (T_C, "no limiar $T_c$"),
             (0.30, "acima do limiar"), (0.50, "bem acima")]
    seq = LinearSegmentedColormap.from_list(
        "azul", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.15))
    for ax, (T, desc) in zip(axs, casos):
        # o maior surto entre 40 sementes, para que a estrutura apareça
        melhor = None
        for s in range(40):
            r = simular(L, T, 1, rng=1000 + s)
            n = (r["estado"] == R).sum()
            if melhor is None or n > melhor[0]:
                melhor = (n, r)
        r = melhor[1]
        m = r["estado"] == R
        tempo = np.ma.masked_where(~m, r["t_infeccao"] / max(1, r["passos"]))
        ax.set_facecolor("white")
        ax.imshow(tempo, cmap=seq, interpolation="nearest", vmin=0, vmax=1)
        D, *_ = dimensao_caixas(m, s_min=2, s_max=L // 16)
        ax.set_title(virgula(f"T = {T:.4f}" if T == T_C else f"T = {T:.2f}")
                     + f"\n{desc}", color=TINTA, fontsize=7.5)
        ax.text(0.03, 0.03, virgula(f"{m.mean()*100:.1f}% atingidos\n$D$ = {D:.2f}"),
                transform=ax.transAxes, fontsize=6.5, color=TINTA,
                bbox=dict(fc="white", ec=EIXO, lw=0.5, pad=2))
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(EIXO)
    sm = plt.cm.ScalarMappable(cmap=seq, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axs, fraction=0.012, pad=0.01)
    cb.set_label("momento da infecção\n(fração da duração)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    fig.savefig(os.path.join(FIG, "F1_padroes.png"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figura 2
def figura2():
    e1 = ler("e1_tamanho_final.csv")
    e2 = ler("e2_travessia.csv")
    e4 = ler("e4_curva.csv")
    par = json.load(open(os.path.join(RES, "parametros.json")))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))

    ax = axs[0]
    for tau, cor, mk in [("1", AZUL, "o"), ("2", LARANJA, "s"), ("4", VERDE_AGUA, "^")]:
        rr = [r for r in e1 if r["tau"] == tau]
        ax.plot([float(r["T"]) for r in rr], [float(r["ataque_medio"]) for r in rr],
                color=cor, marker=mk, ms=3, lw=1.2, label=f"$\\tau$ = {tau}")
    rr = [r for r in e1 if r["tau"] == "1"]
    ax.plot([float(r["T"]) for r in rr], [float(r["campo_medio_r_inf"]) for r in rr],
            color=TINTA2, ls="--", lw=1.4, label="campo médio")
    ax.axvline(1 / 8, color=TINTA2, lw=0.8, ls=":")
    ax.axvline(T_C, color=TINTA, lw=0.8, ls=":")
    ax.text(1 / 8, 1.07, "$R_0$=1", ha="center", fontsize=6.5, color=TINTA2, clip_on=False)
    ax.text(T_C, 1.07, "$T_c$", ha="center", fontsize=7, color=TINTA, clip_on=False)
    ax.set_xlabel("transmissibilidade $T$")
    ax.set_ylabel("fração final atingida")
    ax.set_xlim(0.05, 0.8); ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="lower right", handlelength=1.6, title="autômato / EDO",
              title_fontsize=6.5)
    rotulo(ax, "a")

    ax = axs[1]
    for L, cor, mk in [("64", AZUL, "o"), ("128", LARANJA, "s"), ("256", VERDE_AGUA, "^")]:
        rr = [r for r in e2 if r["L"] == L]
        ax.plot([float(r["T"]) for r in rr], [float(r["P_atravessa"]) for r in rr],
                color=cor, marker=mk, ms=3, lw=1.2, label=f"L = {L}")
    ax.axvline(T_C, color=TINTA, lw=0.8, ls=":")
    ax.text(T_C + 0.001, 0.03, "$T_c$ (literatura)", fontsize=6.5, color=TINTA)
    ax.set_xlabel("transmissibilidade $T$")
    ax.set_ylabel("P(epidemia atravessa a grade)")
    ax.legend(loc="upper left")
    rotulo(ax, "b")

    ax = axs[2]
    t = np.array([float(r["t"]) for r in e4])
    ax.semilogy(t, [max(float(r["I_automato"]), 1e-7) for r in e4], color=AZUL,
                label="autômato celular")
    ax.semilogy(t, [max(float(r["I_edo"]), 1e-7) for r in e4], color=TINTA2,
                ls="--", label="EDO SIR, mesmo $R_0$")
    ax.set_xlim(0, t.max()); ax.set_ylim(1e-6, 1)
    ax.set_xlabel("tempo (passos)")
    ax.set_ylabel("fração infectada $I(t)$")
    ax.legend(loc="upper right")
    ax.set_title(virgula(f"T = {par['e4']['T']}, $\\tau$ = {par['e4']['tau']}"), fontsize=7, color=TINTA2)
    rotulo(ax, "c")
    for a in axs:
        eixos_virgula(a)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(FIG, "F2_limiar_e_curvas.png"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figura 3
def figura3():
    perf = json.load(open(os.path.join(RES, "e3_perfis.json")))
    e3 = ler("e3_dimensao.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))

    ax = axs[0]
    sier = regra90(1024)
    s, n = contagem_caixas(sier)
    sel = (s >= 2) & (s <= 128)
    ax.loglog(s[sel], n[sel], color=LARANJA, marker="s", ms=3.5, lw=1.2,
              label="Regra 90 (Sierpinski), $D$ = 1,585")
    chave_c = [k for k in perf if abs(float(k) - T_C) < 1e-3][0]
    for k, cor, mk, nome in [(chave_c, AZUL, "o", "epidemia em $T_c$"),
                             ("0.5000", VERDE_AGUA, "^", "epidemia em T = 0,50")]:
        s = np.array(perf[k]["s"]); n = np.array(perf[k]["N_medio"])
        sel = (s >= 2) & (s <= 64)
        ax.loglog(s[sel], n[sel], color=cor, marker=mk, ms=3.5, lw=1.2, label=nome)
    # retas de referência
    x = np.array([2, 64])
    ax.loglog(x, 6e5 * x ** -2.0, color=TINTA2, lw=0.8, ls=":")
    ax.text(2.2, 6e5 * 2 ** -2.0 * 1.5, "inclinação −2", fontsize=6.5, color=TINTA2)
    ax.set_xlabel("lado da caixa $s$ (células)")
    ax.set_ylabel("caixas ocupadas $N(s)$")
    ax.legend(loc="lower left")
    rotulo(ax, "a")

    ax = axs[1]
    T = np.array([float(r["T"]) for r in e3])
    for col, ep, cor, mk, nome in [("D_caixas", "D_caixas_ep", AZUL, "o", "contagem de caixas"),
                                   ("D_massa_raio", "D_massa_raio_ep", LARANJA, "s", "massa-raio")]:
        ax.errorbar(T, [float(r[col]) for r in e3], yerr=[1.96 * float(r[ep]) for r in e3],
                    color=cor, marker=mk, ms=3.5, lw=1.2, capsize=2, label=nome)
    ax.axhline(D_PERC, color=TINTA, lw=0.8, ls=":")
    ax.text(0.47, D_PERC - 0.035, "91/48 = 1,896 (teoria)", fontsize=6.5, color=TINTA, ha="right")
    ax.axhline(2, color=TINTA2, lw=0.8, ls="--")
    ax.axvline(T_C, color=TINTA, lw=0.8, ls=":")
    ax.text(T_C + 0.003, 1.62, "$T_c$", fontsize=7, color=TINTA)
    ax.set_xlabel("transmissibilidade $T$")
    ax.set_ylabel("dimensão fractal $D$")
    ax.set_ylim(1.35, 2.06)
    ax.legend(loc="lower right")
    rotulo(ax, "b")
    eixos_virgula(ax)

    fig.tight_layout(w_pad=2)
    fig.savefig(os.path.join(FIG, "F3_dimensao.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    figura1(); print("F1 ok")
    figura2(); print("F2 ok")
    figura3(); print("F3 ok")
