# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.2.6", "pandas==2.3.3", "sympy>=1.13"]
# ///
"""Full β equation (output 3) of the best and of the median 5x3 model, expanded, for the monograph.

    uv run scripts/equacao_beta.py --results D:/ProjetosPessoais/TCC/results/e2/t48

"Best" and "median" are chosen by the mean RMSE of the β output over the three confirmatory tracks (Wang 3.1, 8.1,
3.2). Reuses the expansion of inspect_equations.py. Monomials with the same |coefficient| are grouped, e.g.
0.0034 (a_y[k-3] - v_y[k-3]). A bare terminal is the previous sample (lag 1); β is in degrees.
Writes <out>/equacao_beta_melhor.tex and <out>/equacao_beta_mediano.tex (displayed equations for the monograph).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspect_equations import expand, read_equation  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
BS = chr(92)
NL = BS * 2
SIMB = {"vx": "v_x", "vy": "v_y", "beta": BS + "beta", "ax": "a_x", "ay": "a_y", "w_f": BS + "omega_f",
        "w_r": BS + "omega_r", "r": BS + "dot" + BS + "psi"}


def monomios(genes, theta):
    total = sp.Float(theta[0])
    for g, th in zip(genes[1:], theta[1:], strict=True):
        total += th * expand(g)
    return sp.expand(total).as_coefficients_dict()


def simbolo(sym):
    nome, lag = str(sym).rsplit("_", 1)
    return f"{SIMB[nome]}[k-{lag}]"


def termo_tex(term):
    fat = []
    for s, e in sorted(term.as_powers_dict().items(), key=lambda t: str(t[0])):
        fat.append(f"{simbolo(s)}^{int(e)}" if e != 1 else simbolo(s))
    return (BS + ",").join(fat)


def coef_tex(c):
    a = abs(c)
    if 1e-3 <= a < 1e3:
        return f"{a:.4f}".replace(".", "{,}")
    m, e = f"{a:.3e}".split("e")
    return m.replace(".", "{,}") + BS + "times10^{" + str(int(e)) + "}"


def equacao_tex(const, itens, rotulo):
    grupos = {}
    for t, c in itens:
        grupos.setdefault(f"{abs(c):.5e}", []).append((t, c))
    sep = " " + NL + "\n        &"
    sep_in = " " + NL + "\n        &" + BS + "quad "
    partes = []
    for g in sorted(grupos.values(), key=lambda g: -abs(g[0][1])):
        s0 = 1 if g[0][1] > 0 else -1
        termos = [(" + " if c * s0 > 0 else " - ") + termo_tex(t) for t, c in g]
        termos[0] = termos[0][3:]
        if len(g) == 1:
            corpo = BS + "," + termos[0]
        else:
            blocos = [termos[i:i + 2] for i in range(0, len(termos), 2)]
            interno = sep_in.join("".join(b) for b in blocos)
            corpo = BS + "bigl(" + interno + BS + "bigr)"
        partes.append(("+" if s0 > 0 else "-") + " " + coef_tex(g[0][1]) + corpo)
    linhas, atual, tam = [], [], 0
    for p in partes:
        n = len(p) if len(p) < 160 else 160
        if atual and (tam + n > 90):
            linhas.append(" ".join(atual))
            atual, tam = [], 0
        atual.append(p)
        tam += n
    if atual:
        linhas.append(" ".join(atual))
    c0 = ("-" if const < 0 else "") + coef_tex(const)
    return (BS + "begin{equation}\n    " + BS + "begin{aligned}\n        " + BS + "hat" + BS + "beta[k] &= " + c0
            + sep + sep.join(linhas) + "\n    " + BS + "end{aligned}\n    " + BS + "label{" + rotulo + "}\n" + BS
            + "end{equation}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=str(ROOT / "results/e2/t48"))
    ap.add_argument("--out", default=str(ROOT / "monografia/tabelas"))
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    b = pd.read_csv(res / "analise" / "por_modelo_beta.csv")
    b = b[(b["arm"] == "5x3") & (b["variante"] == "B_out") & b["role"].isin(["testA", "testB", "testC"]) & b["ok"]]
    sc = b.groupby("modelo")["rmse"].mean().sort_values()
    led = pd.read_csv(res / "5x3" / "attempts.csv")
    led = led[led["status"] == "approved"].set_index("model")["attempt"]
    out.mkdir(parents=True, exist_ok=True)
    for rot, m in {"melhor": sc.index[0], "mediano": sc.index[(len(sc) - 1) // 2]}.items():
        genes, thetas = read_equation(res / "5x3" / "attempts" / f"attempt_{int(led[m]):03d}" / "equation.txt")
        mon = monomios(genes[3], thetas[2])
        itens = sorted(((t, float(c)) for t, c in mon.items() if t.free_symbols), key=lambda x: -abs(x[1]))
        const = float(mon.get(sp.Integer(1), 0.0))
        tex = equacao_tex(const, itens, f"eq:beta_{rot}")
        (out / f"equacao_beta_{rot}.tex").write_text(tex, encoding="utf-8")
        print(f"{rot}: {m} (RMSE médio nas 3 pistas confirmatórias {sc[m]:.3f}°, {len(itens)} monômios)\n{tex}")


if __name__ == "__main__":
    main()
