# A forma fractal de uma epidemia perto do limiar

Trabalho final de **Fundamentos de Autômatos Celulares** e **Epidemiologia** (BSI-UFRPE, 2026.2), feito como entrega única para as duas disciplinas.
Autora: **Maria Fernanda Alves de Albuquerque**.

📄 **Artigo:** [`artigo/artigo.pdf`](artigo/artigo.pdf) (4 páginas, no formato Scientific Reports)
🤖 **Prompts de IA:** [`PROMPTS.md`](PROMPTS.md)

## Do que se trata

É um autômato celular SIR estocástico numa grade 2D. Cada célula é um indivíduo e só contagia os 8 vizinhos (vizinhança de Moore). O projeto compara o autômato com o SIR de equações diferenciais (Keeling & Rohani, caps. 1–2) e mede a **dimensão de similaridade / dimensão fractal** da área atingida (Schiff, cap. 1).

Três resultados:

1. **O espaço dobra o limiar.** O campo médio prevê epidemia a partir de T = 0,125 (R₀ = 8T = 1). O autômato só tem surtos grandes a partir de T ≈ 0,25. Em T = 0,20 o campo médio prevê 64% da população atingida e o autômato atinge 0,07%.
2. **O que importa é a transmissibilidade total por contato**, T = 1 − (1 − p)^τ. As curvas para períodos infecciosos τ = 1, 2 e 4 se sobrepõem.
3. **No limiar, a mancha da epidemia é fractal.** A dimensão medida é D ≈ 1,87 (massa-raio) e 1,85 (contagem de caixas). O valor teórico da percolação é 91/48 ≈ 1,896. Acima do limiar, D volta a 2.

O estimador de dimensão é validado no triângulo de Sierpinski gerado pela Regra 90 da [aula P4 de Princeton](https://www.cs.princeton.edu/courses/archive/fall02/cs126/lectures/P4-4up.pdf), onde dá D = 1,585 = log 3 / log 2.

## A regra do autômato

Estados: S (suscetível), I (infectado), R (recuperado). A cada passo, todas as células são atualizadas ao mesmo tempo:

- uma célula **S** com *k* vizinhos **I** vira **I** com probabilidade 1 − (1 − p)^k;
- uma célula **I** fica infecciosa por τ passos e depois vira **R**;
- **R** é permanente.

## Como rodar

Precisa de Python 3.10+.

```bash
pip install -r requirements.txt

cd codigos
python verificacoes.py        # 15 verificações (~1 s)
python experimentos.py        # E1–E4 (~4,5 min); use --rapido para um teste de ~15 s
python figuras.py             # figuras F1–F3 em resultados/figuras/
```

Para recompilar o artigo, é preciso ter LaTeX instalado:

```bash
cd artigo
pdflatex artigo.tex
pdflatex artigo.tex
```

## Arquivos

| Caminho | Conteúdo |
|---|---|
| `codigos/modelo.py` | autômato SIR, conversão p ↔ T, EDO do SIR e tamanho final de campo médio |
| `codigos/fractal.py` | contagem de caixas, massa-raio e Regra 90 (Sierpinski) |
| `codigos/verificacoes.py` | testes da regra 1 − (1 − p)^k, da EDO e do estimador de dimensão |
| `codigos/experimentos.py` | E1 tamanho final × T; E2 limiar por travessia; E3 dimensão × T; E4 curva epidêmica |
| `codigos/figuras.py` | gera as figuras do artigo |
| `codigos/resultados/` | CSVs, `parametros.json` (semente, limiar estimado) e figuras |
| `artigo/` | `artigo.tex` e `artigo.pdf` |
| `PROMPTS.md` | prompts de IA usados, transcritos sem edição |

## Referências principais

- Keeling, M. J. & Rohani, P. *Modeling Infectious Diseases in Humans and Animals*, caps. 1–2. Princeton University Press, 2008.
- Schiff, J. L. *Cellular Automata: A Discrete View of the World*, cap. 1. Wiley, 2008.
- Princeton COS 126, Lecture P4: Cellular Automata, 2002.
- Grassberger, P. On the critical behavior of the general epidemic process and dynamical percolation. *Math. Biosci.* 63, 157–172, 1983.

O modelo não foi calibrado com dados de nenhuma doença real. Os resultados são qualitativos.
