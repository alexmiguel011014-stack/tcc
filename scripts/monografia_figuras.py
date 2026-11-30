# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.2.6", "pandas==2.3.3", "matplotlib==3.10.8", "openpyxl>=3.1"]
# ///
"""GOALS 5 item 5.4.1: vector figures for the monograph.

Time series from the partnership data go to <out>/dados/ (gitignored, CLAUDE.md); aggregated figures go to <out>/.

    uv run scripts/monografia_figuras.py --results D:/ProjetosPessoais/TCC/results/e2/t48 --data D:/ProjetosPessoais/TCC/Database
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, ScalarFormatter  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
CM = 1 / 2.54
W = 15 * CM
ROLES = ["train", "val", "testA", "testB", "testC"]
PISTA = {"train": "Wang 2.1\n(treino)", "val": "Wang 2.2\n(validação)", "testA": "Wang 3.1\n(validação)",
         "testB": "Wang 8.1\n(validação)", "testC": "Wang 3.2\n(validação)"}
TEST = ["testA", "testB", "testC"]
VAR = ["A", "B_out", "B_atan2", "C"]
ROT = {"A": "5×2 + atan2", "B_out": "5×3, saída 3", "B_atan2": "5×3 + atan2", "B": "5×3", "C": "5×1"}
COR = {"A": "#1f4e79", "B_out": "#7b3294", "B_atan2": "#2e7d32", "B": "#7b3294", "C": "#e08a00"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.grid": True, "grid.linestyle": ":", "grid.alpha": 0.6, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def check_final(res):
    estado = (Path(res) / "analise" / "ESTADO.txt").read_text(encoding="utf-8")
    if not estado.startswith("FINAL"):
        sys.exit(f"analise/ESTADO.txt não é FINAL — rode notebooks/E2_analise_beta.ipynb na pasta final:\n{estado}")


def _virgula(fig):
    """Vírgula decimal nos eixos numéricos (o texto do TCC está em português)."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}".replace(".", ",").replace("-", "−")))


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    _virgula(fig)
    fig.savefig(path)
    plt.close(fig)
    print("  ", path)


def sinais_wang21(data, out):
    df = pd.read_excel(Path(data) / "wang21dv_bic_MGGP.xlsx", header=None)
    t = np.arange(len(df)) / 200
    beta = np.degrees(np.arctan2(df[17].to_numpy(float), df[18].to_numpy(float)))
    spec = [(14, r"$a_x$ [m/s²]"), (2, r"$a_y$ [m/s²]"), (22, r"$\omega_f$ [rad/s]"), (23, r"$\omega_r$ [rad/s]"),
            (11, r"$\dot\psi$ [rad/s]"), (18, r"$v_x$ [m/s]"), (17, r"$v_y$ [m/s]"), ("beta", r"$\beta$ [graus]")]
    # GOALS 6.3.1: 4 x 2, column-major (left a-d inputs, right e-h); beta is panel (h), no separate figure
    fig, axes = plt.subplots(4, 2, figsize=(W, 12 * CM), sharex=True, layout="constrained")
    for i, (ax, (c, lab)) in enumerate(zip(axes.T.flat, spec, strict=True)):
        ax.plot(t, beta if c == "beta" else df[c].to_numpy(float), lw=0.5, color="#1f4e79")
        ax.set_ylabel(lab, fontsize=8.5)
        ax.text(0.01, 0.92, f"({'abcdefgh'[i]})", transform=ax.transAxes, va="top", fontsize=9,
                bbox={"fc": "white", "ec": "none", "pad": 1})
        ax.margins(x=0)
    for ax in axes[-1]:
        ax.set_xlabel("tempo [s]")
    fig.align_ylabels(axes[:, 0])
    fig.align_ylabels(axes[:, 1])
    save(fig, out / "dados" / "sinais_wang21.pdf")


def evolucao_ic(ic_tabelas, out):
    """RMSE médio de cada treinamento da busca da IC. Cada faixa colorida é um valor de nTerms (1 a 7); dentro dela,
    maxHeight cresce de 1 a 7 (treinamento = 7 * (nTerms - 1) + maxHeight)."""
    df = pd.read_csv(Path(ic_tabelas) / "dados_consolidados.csv")
    g = df.groupby(["nDelays", "treinamento"])["rmse_medio"].mean().reset_index()
    ordem = sorted(g["nDelays"].unique(), key=lambda s: len(s))
    fig, ax = plt.subplots(figsize=(W, 9.5 * CM))
    faixas = ["#e41a1c", "#ff7f00", "#c2a500", "#4daf4a", "#00a5a5", "#377eb8", "#984ea3"]
    for k, cor in enumerate(faixas):
        ax.axvspan(7 * k + 0.5, 7 * k + 7.5, color=cor, alpha=0.13, lw=0)
        ax.text(7 * k + 4, 1.0, f"nTerms = {k + 1}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=8, color=cor)
    for nd, cor, m in zip(ordem, ["#b2182b", "#1f4e79", "#2e7d32"], ["o", "s", "^"], strict=True):
        s = g[g["nDelays"] == nd].sort_values("treinamento")
        ax.plot(s["treinamento"], s["rmse_medio"], marker=m, ms=3.5, lw=0.9, color=cor, label=f"atrasos = {nd}")
    ax.set_yscale("log")
    ticks = [0.2, 0.3, 0.5, 1, 2, 5, 10]
    ax.set_yticks(ticks, [f"{v:g}".replace(".", ",") for v in ticks])
    ax.minorticks_off()
    ax.set_xticks(range(1, 50), [str((t - 1) % 7 + 1) for t in range(1, 50)], fontsize=7)
    ax.set_xlabel("maxHeight (de 1 a 7 dentro de cada faixa de nTerms)")
    ax.text(0, 1.09, "RMSE médio [m/s], escala logarítmica", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9)
    ax.set_xlim(0.5, 49.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=8.5, ncol=3,
              title="janela de atrasos", title_fontsize=8.5)
    save(fig, out / "evolucao_ic.pdf")


def boxplots(res, out):
    beta = pd.concat([pd.read_csv(Path(res) / "analise" / "por_modelo_beta.csv"),
                      pd.read_csv(Path(res) / "analise" / "por_modelo_beta_5x1.csv")], ignore_index=True)
    vel = pd.read_csv(Path(res) / "analise" / "por_modelo_vel.csv")
    beta, vel = beta[beta["ok"]], vel[vel["ok"]]
    base = pd.read_csv(Path(res) / "analise" / "baselines.csv").set_index("role")

    fig, axes = plt.subplots(1, len(ROLES), figsize=(W, 6.5 * CM))
    for ax, role in zip(axes, ROLES, strict=True):
        dados = [beta[(beta["role"] == role) & (beta["variante"] == v)]["rmse"].to_numpy() for v in VAR]
        bp = ax.boxplot(dados, patch_artist=True, widths=0.6, medianprops={"color": "black"},
                        flierprops={"ms": 3})
        for patch, v in zip(bp["boxes"], VAR, strict=True):
            patch.set_facecolor(COR[v])
            patch.set_alpha(0.55)
        ax.axhline(base.loc[role, "rmse_beta_zero"], color="black", ls="--", lw=0.8)
        ax.set_xticks([])
        ax.set_title(PISTA[role], fontsize=8.5)
    axes[0].set_ylabel(r"RMSE de $\beta$ [graus]")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=COR[v], alpha=0.55) for v in VAR]
    handles.append(plt.Line2D([], [], color="black", ls="--", lw=0.8))
    fig.legend(handles, [ROT[v] for v in VAR] + [r"$\hat\beta = 0$"], loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.tight_layout()
    save(fig, out / "rmse_beta_boxplot.pdf")

    fig, axes = plt.subplots(1, 2, figsize=(W, 6.5 * CM))
    for ax, (col, lab) in zip(axes, [("rmse_vx", r"RMSE de $v_x$ [m/s]"), ("rmse_vy", r"RMSE de $v_y$ [m/s]")],
                              strict=True):
        pos, dados, cores = [], [], []
        for i, role in enumerate(ROLES):
            for j, arm in enumerate(["5x2", "5x3"]):
                pos.append(i * 3 + j)
                dados.append(vel[(vel["role"] == role) & (vel["arm"] == arm)][col].to_numpy())
                cores.append(COR["A"] if arm == "5x2" else COR["B"])
        bp = ax.boxplot(dados, positions=pos, patch_artist=True, widths=0.8, medianprops={"color": "black"},
                        flierprops={"ms": 3})
        for patch, c in zip(bp["boxes"], cores, strict=True):
            patch.set_facecolor(c)
            patch.set_alpha(0.55)
        ax.set_xticks([i * 3 + 0.5 for i in range(len(ROLES))], [PISTA[r].split("\n")[0] for r in ROLES], rotation=30)
        ax.set_ylabel(lab)
        # one 5x3 model has a huge error on Wang 2.1 (limitations section): clip it and say so on the plot
        top = np.nanpercentile(vel[col], 99) * 1.15
        extremo = vel[col] > top
        ax.set_ylim(0, top)
        if extremo.any():
            onde = ", ".join(sorted({PISTA[r].split("\n")[0] for r in vel.loc[extremo, "role"]}))
            ax.text(0.02, 0.97, f"{int(extremo.sum())} valor(es) fora da escala ({onde})", transform=ax.transAxes,
                    va="top", fontsize=7.5)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=COR[c], alpha=0.55) for c in ("A", "B")]
    fig.legend(handles, ["5×2", "5×3"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08), frameon=False)
    fig.tight_layout()
    save(fig, out / "rmse_vxvy_boxplot.pdf")


def _curvas(res, role):
    """(t, β referência, β do 5×2 + atan2, β da saída 3 do 5×3), em graus, com o modelo mediano de cada grupo."""
    beta = pd.read_csv(Path(res) / "analise" / "por_modelo_beta.csv")
    beta = beta[beta["ok"]]

    def mediano(arm, var):
        s = beta[(beta["arm"] == arm) & (beta["variante"] == var) & (beta["role"] == role)]
        return s.iloc[(s["rmse"] - s["rmse"].median()).abs().argsort().iloc[0]]["modelo"]

    zA = np.load(Path(res) / "5x2" / "predictions" / f"{mediano('5x2', 'A')}.npz", allow_pickle=False)
    zB = np.load(Path(res) / "5x3" / "predictions" / f"{mediano('5x3', 'B_out')}.npz", allow_pickle=False)
    n = min(len(zA[f"{role}_yd"]), len(zB[f"{role}_yd"]))  # cada modelo descarta o seu maior atraso no início
    yd = zA[f"{role}_yd"][-n:]
    b = np.degrees(np.arctan2(yd[:, 1], yd[:, 0]))
    bA = np.degrees(np.arctan2(zA[f"{role}_yp"][-n:, 1], zA[f"{role}_yp"][-n:, 0]))
    return np.arange(n) / 200, b, bA, zB[f"{role}_yp"][-n:, 2]


def _curvas_ext(res, role):
    """Como _curvas, mas com o modelo mediano e o melhor (menor RMSE na pista) de cada grupo.
    Devolve (t, β referência, {rótulo: β estimado}) em graus."""
    beta = pd.read_csv(Path(res) / "analise" / "por_modelo_beta.csv")
    beta = beta[beta["ok"]]
    sel = {}
    beta = pd.concat([beta, pd.read_csv(Path(res) / "analise" / "por_modelo_beta_5x1.csv").query("ok")], ignore_index=True)
    for arm, var in (("5x2", "A"), ("5x3", "B_out"), ("5x1", "C")):
        s = beta[(beta["arm"] == arm) & (beta["variante"] == var) & (beta["role"] == role)]
        sel[(arm, "mediano")] = s.iloc[(s["rmse"] - s["rmse"].median()).abs().argsort().iloc[0]]["modelo"]
        sel[(arm, "melhor")] = s.iloc[s["rmse"].argmin()]["modelo"]
    zs = {k: np.load(Path(res) / k[0] / "predictions" / f"{m}.npz", allow_pickle=False) for k, m in sel.items()}
    # o free-run MISO (5x1) devolve a pista inteira, com as primeiras lagMax+1 amostras copiadas da referência
    zs = {k: (z if k[0] != "5x1" else {nm: z[nm][int(np.argmax(np.abs(z["train_yd"][:, 0] - z["train_yp"][:, 0]) > 1e-9)):]
                                       for nm in z.files}) for k, z in zs.items()}
    n = min(len(z[f"{role}_yd"]) for z in zs.values())      # cada modelo descarta o seu maior atraso no início
    yd = zs[("5x2", "mediano")][f"{role}_yd"][-n:]
    b = np.degrees(np.arctan2(yd[:, 1], yd[:, 0]))
    est = {}
    for (arm, tipo), z in zs.items():
        yp = z[f"{role}_yp"][-n:]
        est[(arm, tipo)] = np.degrees(np.arctan2(yp[:, 1], yp[:, 0])) if arm == "5x2" else yp[:, -1]
    return np.arange(n) / 200, b, est


ESTILO = {("5x2", "mediano"): ("5×2 + atan2, modelo mediano", "#0057e7", "--", 0.8),
          ("5x2", "melhor"): ("5×2 + atan2", "#0057e7", "-", 0.8),
          ("5x3", "mediano"): ("5×3, saída 3, modelo mediano", "#d00000", "--", 0.8),
          ("5x3", "melhor"): ("5×3, saída 3", "#d00000", "-", 0.8),
          ("5x1", "mediano"): ("5×1, modelo mediano", "#00a650", "--", 0.8),
          ("5x1", "melhor"): ("5×1", "#00a650", "-", 0.8)}


def sobreposicao(res, out):
    """Uma figura por pista (treino e as quatro de validação): β simulado e, logo abaixo, o erro de estimação.
    Por grupo, mostra só o melhor modelo (menor RMSE na própria pista)."""
    pistas = ["val", "testA", "testB", "testC"]
    for role in ["train", *pistas]:
        t, b, est = _curvas_ext(res, role)
        fig = plt.figure(figsize=(W, 10.5 * CM))
        gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1], hspace=0.08)
        ax = fig.add_subplot(gs[0])
        ae = fig.add_subplot(gs[1], sharex=ax)
        ax.plot(t, b, color="black", lw=1.3, label=r"$\beta$ de referência")
        for key, (rot, cor, ls, lw) in ESTILO.items():
            if key[1] != "melhor":      # só o melhor modelo de cada grupo (o mediano deixava a figura carregada)
                continue
            ax.plot(t, est[key], color=cor, ls=ls, lw=lw + 0.2, label=rot)
            ae.plot(t, b - est[key], color=cor, ls=ls, lw=lw + 0.2)
        ae.axhline(0, color="black", lw=0.7)
        ax.set_title(PISTA[role].replace("\n", " "), fontsize=10, loc="left")
        ax.text(0.005, 0.96, r"$\beta$ [graus]", transform=ax.transAxes, ha="left", va="top", fontsize=8.5)
        ae.text(0.005, 0.94, "erro [graus]", transform=ae.transAxes, ha="left", va="top", fontsize=8.5)
        ax.tick_params(labelbottom=False)
        ax.margins(x=0)
        ae.margins(x=0)
        ae.set_xlabel("tempo [s]")
        h, lab = ax.get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=False, fontsize=8)
        save(fig, out / "dados" / f"sobreposicao_{role}.pdf")

    # versão compacta (β à esquerda, erro à direita), usada nos slides da defesa
    dados = {r: _curvas(res, r) for r in pistas}
    fig, axes = plt.subplots(len(pistas), 2, figsize=(W, 4 * 3.1 * CM + 1.2 * CM), gridspec_kw={"width_ratios": [2, 1.3]})
    for (ax, ae), role in zip(axes, pistas, strict=True):
        t, b, bA, bB = dados[role]
        ax.plot(t, b, color="black", lw=0.8, label=r"$\beta$ de referência")
        ax.plot(t, bA, color=COR["A"], lw=0.7, ls="--", label="5×2 + atan2 (modelo mediano)")
        ax.plot(t, bB, color=COR["B_out"], lw=0.7, label="5×3, saída 3 (modelo mediano)")
        ae.plot(t, b - bA, color=COR["A"], lw=0.7, ls="--")
        ae.plot(t, b - bB, color=COR["B_out"], lw=0.7)
        ae.axhline(0, color="black", lw=0.5)
        ax.set_ylabel(r"$\beta$ [graus]")
        ae.set_ylabel("erro [graus]")
        ax.set_title(PISTA[role].replace("\n", " "), fontsize=9, loc="left")
        ax.margins(x=0)
        ae.margins(x=0)
    axes[-1][0].set_xlabel("tempo [s]")
    axes[-1][1].set_xlabel("tempo [s]")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    save(fig, out / "dados" / "sobreposicao_beta.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=str(ROOT / "results/e2/t48"))
    ap.add_argument("--data", default=str(ROOT / "Database"))
    ap.add_argument("--ic-tabelas", default="D:/ProjetosPessoais/IC/TreinamentoMGGP_2_0/Relatorio_resultados/tabelas")
    ap.add_argument("--out", default=str(ROOT / "monografia/figuras"))
    ap.add_argument("--somente", choices=["sobreposicao", "evolucao_ic"], help="regera só esta figura")
    a = ap.parse_args()
    out = Path(a.out)
    check_final(a.results)
    if a.somente == "sobreposicao":
        sobreposicao(a.results, out)
        return
    if a.somente == "evolucao_ic":
        evolucao_ic(a.ic_tabelas, out)
        return
    sinais_wang21(a.data, out)
    evolucao_ic(a.ic_tabelas, out)
    boxplots(a.results, out)
    sobreposicao(a.results, out)


if __name__ == "__main__":
    main()
