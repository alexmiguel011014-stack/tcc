# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pandas==2.3.3"]
# ///
"""GOALS 5 item 5.4.2: LaTeX tables for the monograph, generated from the analysis CSVs (never typed by hand).

    uv run scripts/monografia_tabelas.py --results D:/ProjetosPessoais/TCC/results/e2/t48
reads  <results>/analise/*.csv (incl. r2_por_modelo.csv, from scripts/calcular_r2.py), <results>/params.json, and <results>/../../{e0,e1,e1b}/*.csv
writes monografia/tabelas/{parametros,pistas,divergencias,resumo_beta,resumo_vel,desempenho_beta,desempenho_vel,testes,referencias_beta,
       estrutura_beta}.tex
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
ROLES = ["train", "val", "testA", "testB", "testC"]
PISTA = {"train": "Wang 2.1 (treino)", "val": "Wang 2.2 (validação)", "testA": "Wang 3.1 (validação)",
         "testB": "Wang 8.1 (validação)", "testC": "Wang 3.2 (validação)"}
TEST = ["testA", "testB", "testC"]
VAR = {"A": "5×2 + atan2", "B_out": "5×3, saída 3", "B_atan2": "5×3 + atan2", "B": "5×3", "C": "5×1"}
REV = r"\rev{[REV 5×1: tabela atualizada com os 30 modelos 5×3 e o grupo 5×1.]}"   # texto novo/alterado sai em azul
FONTE = r"\fonte{Elaboração própria. " + REV + "}"


def num(x, d=4):
    if pd.isna(x):
        return "--"
    return f"{x:.{d}f}".replace(".", ",").replace("-", "$-$")


def pval(p):
    if pd.isna(p):
        return "--"
    return "$<$0,0001" if p < 1e-4 else num(p, 4)


def table(caption, label, colspec, header, rows, nota=None, size=r"\small", resize=False, fonte=FONTE):
    body = "\n".join("        " + " & ".join(r) + r" \\" for r in rows)
    nota = f"\n    \\par\\footnotesize Nota: {nota}" if nota else ""
    ini, fim = ("\\resizebox{\\textwidth}{!}{%\n    ", "}") if resize else ("", "")  # evita estouro da margem
    return (f"\\begin{{table}}[htbp]\n    \\centering\n    \\caption{{{caption}}}\n    \\label{{{label}}}\n"
            f"    {size}\n    {ini}\\begin{{tabular}}{{{colspec}}}\n        \\toprule\n        {header} \\\\\n"
            f"        \\midrule\n{body}\n        \\bottomrule\n    \\end{{tabular}}{fim}{nota}\n    {fonte}\n\\end{{table}}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=str(ROOT / "results/e2/t48"))
    ap.add_argument("--out", default=str(ROOT / "monografia/tabelas"))
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    an = res / "analise"
    estado = (an / "ESTADO.txt").read_text(encoding="utf-8")
    if not estado.startswith("FINAL"):
        sys.exit(f"analise/ESTADO.txt não é FINAL:\n{estado}")
    out.mkdir(parents=True, exist_ok=True)
    tabs = {}

    p = json.loads((res / "params.json").read_text(encoding="utf-8"))
    pp = p["params"]
    rows = [["Número de gerações", str(pp["generations"])], ["Tamanho da população", str(pp["populationSize"])],
            ["Atrasos (\\textit{nDelays})", str(pp["nDelays"])], ["Termos por saída (\\textit{nTerms})", str(pp["nTerms"])],
            ["Profundidade máxima (\\textit{maxHeight})", str(pp["maxHeight"])],
            ["Regime de avaliação no treinamento", f"\\textit{{Multi-shooting}} ($K = {pp['k']}$)"],
            ["Regime de avaliação na validação", "\\textit{Free-run}"],
            ["Taxa de mutação", num(pp["mutationRate"], 1)], ["Taxa de cruzamento", num(pp["crossoverRate"], 1)],
            ["Elitismo", f"{pp['elitePercentage']}\\%"], ["Operadores", "$+$, $-$, $\\times$"],
            ["Aptidão", "média simples do RMSE das saídas"],
            ["Unidade de $\\beta$ nos grupos 5×3 e 5×1", "graus"],
            ["Execuções independentes por grupo", f"{p['runs']} (semente $= {p['base_seed']} +$ tentativa)"],
            ["Critério de aprovação", f"$0 < \\mathrm{{RMSE}}(\\text{{Wang 2.2}}, \\textit{{Free-run}}) < {p['gate_max']:g}$"],
            ["Regra de fracasso", f"{p['max_consecutive_fail']} reprovações seguidas"]]
    tabs["parametros"] = table("Parâmetros do MGGP (configuração T48 da IC) e do protocolo de treinamento.",
                               "tab:parametros", "ll", r"\textbf{Parâmetro} & \textbf{Valor}", rows,
                               fonte=r"\fonte{Adaptado de \citeonline{sacramento2026} e \citeonline{rodrigues2024}. " + REV + "}")

    base = pd.read_csv(an / "baselines.csv").set_index("role")
    rows = [[PISTA[r], {"train": "treinamento", "val": "validação (aprovação)"}.get(r, "validação"),
             f"{int(base.loc[r, 'amostras']):d}", num(base.loc[r, "amostras"] / 200, 1),
             num(base.loc[r, "beta_media"], 2), num(base.loc[r, "beta_dp"], 2), num(base.loc[r, "rmse_beta_zero"], 2),
             num(base.loc[r, "rmse_beta_media_treino"], 2)] for r in ROLES]
    tabs["pistas"] = table(
        "Pistas da base de dados, papel no experimento e escala do ângulo de deriva de referência.", "tab:pistas",
        "llrrrrrr", r"\textbf{Pista} & \textbf{Papel} & \textbf{Amostras} & \textbf{Duração [s]} & "
        r"$\bar\beta$ [°] & $\sigma_\beta$ [°] & \multicolumn{2}{c}{RMSE de linha de base [°]}", rows,
        nota=r"amostras após descartar o maior atraso do modelo (200~Hz). Linhas de base: $\hat\beta = 0$ e "
             r"$\hat\beta$ = média de $\beta$ na pista de treino.", size=r"\footnotesize", resize=True,
        fonte=r"\fonte{Elaboração própria.}")

    div = pd.read_csv(an / "divergencias.csv")
    p51 = pd.read_csv(an / "por_modelo_beta_5x1.csv")
    rows = []
    for r in ROLES:
        d = div[div["role"] == r].set_index("arm")
        q = p51[p51["role"] == r]
        rows.append([PISTA[r], f"{int(d.loc['5x2', 'divergiram'])}/{int(d.loc['5x2', 'modelos'])}",
                     f"{int(d.loc['5x3', 'divergiram'])}/{int(d.loc['5x3', 'modelos'])}",
                     f"{int((~q['ok']).sum())}/{len(q)}"])
    tabs["divergencias"] = table("Pares modelo × pista cuja simulação livre divergiu (excluídos da estatística da pista).",
                                 "tab:divergencias", "lccc",
                                 r"\textbf{Pista} & \textbf{5×2} & \textbf{5×3} & \textbf{5×1}", rows)

    rp = pd.read_csv(an / "resumo_por_pista.csv")
    rb = rp[rp["metrica"].str.startswith("RMSE_beta")]
    r51 = pd.read_csv(an / "resumo_5x1.csv").set_index("role")
    rows = []
    for r in ROLES:
        for v in ["A", "B_out", "B_atan2", "C"]:
            s = r51.loc[r] if v == "C" else rb[(rb["role"] == r) & (rb["variante"] == v)].iloc[0]
            rows.append([PISTA[r] if v == "A" else "", VAR[v], str(int(s["n"])), num(s["mediana"], 3),
                         f"[{num(s['q1'], 3)}; {num(s['q3'], 3)}]", num(s["media"], 3), num(s["dp"], 3)])
    tabs["resumo_beta"] = table("RMSE de $\\beta$ (graus) por pista e variante: mediana, intervalo interquartil ([Q1; Q3], o primeiro e o terceiro quartis), "
                                "média e desvio-padrão entre os modelos.", "tab:resumo_beta", "llrcccc",
                                r"\textbf{Pista} & \textbf{Variante} & $n$ & \textbf{Mediana} & \textbf{[Q1; Q3]} & "
                                r"\textbf{Média} & \textbf{Desvio-padrão}", rows, size=r"\footnotesize")

    rv = rp[~rp["metrica"].str.startswith("RMSE_beta")]
    rows = []
    for r in ROLES:
        for v in ["A", "B"]:
            sx = rv[(rv["role"] == r) & (rv["variante"] == v) & (rv["metrica"] == "RMSE_Vx")].iloc[0]
            sy = rv[(rv["role"] == r) & (rv["variante"] == v) & (rv["metrica"] == "RMSE_Vy")].iloc[0]
            rows.append([PISTA[r] if v == "A" else "", "5×2" if v == "A" else "5×3", str(int(sx["n"])),
                         num(sx["mediana"], 3), f"[{num(sx['q1'], 3)}; {num(sx['q3'], 3)}]",
                         num(sy["mediana"], 3), f"[{num(sy['q1'], 3)}; {num(sy['q3'], 3)}]"])
    tabs["resumo_vel"] = table("RMSE de $v_x$ e $v_y$ (m/s) por pista e grupo: mediana e intervalo interquartil entre os "
                               "modelos.", "tab:resumo_vel", "llrcccc",
                               r"\textbf{Pista} & \textbf{Grupo} & $n$ & \multicolumn{2}{c}{$v_x$} & "
                               r"\multicolumn{2}{c}{$v_y$}", rows, size=r"\footnotesize")

    # R² ao lado do RMSE (medida complementar; vem de scripts/calcular_r2.py)
    r2 = pd.read_csv(an / "r2_por_modelo.csv")
    med = r2.groupby(["role", "grandeza", "arm"])[["rmse", "r2"]].median()

    rows = []
    for r in ROLES:
        for v, g, arm in [("A", "beta_A", "5x2"), ("B_out", "beta_B_out", "5x3"), ("B_atan2", "beta_B_atan2", "5x3"),
                          ("C", "beta_C", "5x1")]:
            m = med.loc[(r, g, arm)]
            rows.append([PISTA[r] if v == "A" else "", VAR[v], num(m["rmse"], 3), num(m["r2"], 3)])
    tabs["desempenho_beta"] = table(
        "RMSE (graus) e $R^2$ de $\\beta$ por pista e variante: mediana entre os modelos.", "tab:desempenho_beta", "llcc",
        r"\textbf{Pista} & \textbf{Variante} & \textbf{RMSE} & \textbf{$R^2$}", rows, size=r"\footnotesize")

    rows = []
    for r in ROLES:
        for arm in ["5x2", "5x3"]:
            mx, my = med.loc[(r, "vx", arm)], med.loc[(r, "vy", arm)]
            rows.append([PISTA[r] if arm == "5x2" else "", "5×2" if arm == "5x2" else "5×3",
                         num(mx["rmse"], 3), num(mx["r2"], 3), num(my["rmse"], 3), num(my["r2"], 3)])
    tabs["desempenho_vel"] = table(
        "RMSE (m/s) e $R^2$ de $v_x$ e $v_y$ por pista e grupo: mediana entre os modelos.", "tab:desempenho_vel", "llcccc",
        r"\textbf{Pista} & \textbf{Grupo} & \textbf{RMSE $v_x$} & \textbf{$R^2$ $v_x$} & \textbf{RMSE $v_y$} & "
        r"\textbf{$R^2$ $v_y$}", rows, size=r"\footnotesize")

    te = pd.read_csv(an / "testes.csv")
    te = te[te["confirmatorio"]]
    nome = {("RMSE_beta", "B_out", "A"): r"$\beta$: 5×3 saída 3 $-$ 5×2",
            ("RMSE_beta", "B_atan2", "A"): r"$\beta$: 5×3 atan2 $-$ 5×2",
            ("RMSE_Vx", "B", "A"): r"$v_x$: 5×3 $-$ 5×2", ("RMSE_Vy", "B", "A"): r"$v_y$: 5×3 $-$ 5×2",
            ("RMSE_beta", "B_out", "B_atan2"): r"$\beta$: saída 3 $-$ atan2 (5×3)"}
    rows = []
    for fam in ["Q1", "Q2", "Q3"]:
        for _, t in te[te["familia"] == fam].iterrows():
            rows.append([fam, nome[(t["metrica"], t["g1"], t["g2"])], PISTA[t["pista"]].split(" (")[0],
                         f"{int(t['n1'])}/{int(t['n2'])}", num(t["dif_mediana"], 3),
                         f"[{num(t['ic95_inf'], 3)}; {num(t['ic95_sup'], 3)}]", num(t["efeito"], 2),
                         pval(t["p_holm"])])
    tabs["testes"] = table(
        "Testes estatísticos nas pistas confirmatórias: diferença de medianas com IC95\\% \\textit{bootstrap}, tamanho de "
        "efeito e valor-p corrigido por Holm em cada família.", "tab:testes", "lllcccrc",
        r"\textbf{Q} & \textbf{Comparação} & \textbf{Pista} & $n_1/n_2$ & \textbf{Dif.} & \textbf{IC95\%} & "
        r"\textbf{Efeito} & \textbf{p (Holm)}", rows,
        nota=r"Q1 e Q2: Mann--Whitney, efeito = $\delta$ de Cliff (negativo: o 5×3 erra menos). Q3: Wilcoxon "
             r"pareado por modelo, diferença = mediana das diferenças, efeito = fração de modelos em que a saída 3 "
             r"erra menos. RMSE de $\beta$ em graus; de $v_x$, $v_y$ em m/s.", size=r"\scriptsize")

    t51 = pd.read_csv(an / "testes_5x1.csv")
    t51 = t51[t51["confirmatorio"]]
    nome51 = {"A": r"$\beta$: 5×1 $-$ 5×2 + atan2", "B_out": r"$\beta$: 5×1 $-$ 5×3, saída 3"}
    rows = [[t["familia"], nome51[t["g2"]], PISTA[t["pista"]].split(" (")[0], f"{int(t['n1'])}/{int(t['n2'])}",
             num(t["dif_mediana"], 3), f"[{num(t['ic95_inf'], 3)}; {num(t['ic95_sup'], 3)}]", num(t["efeito"], 2),
             pval(t["p_holm"])] for _, t in t51.iterrows()]
    tabs["testes_5x1"] = table(
        "Comparações exploratórias do grupo 5×1: diferença de medianas do RMSE de "
        "$\\beta$ (graus) com IC95\\% \\textit{bootstrap}, $\\delta$ de Cliff e valor-p corrigido por Holm em cada família.",
        "tab:testes_5x1", "lllcccrc",
        r"\textbf{Q} & \textbf{Comparação} & \textbf{Pista} & $n_1/n_2$ & \textbf{Dif.} & \textbf{IC95\%} & "
        r"\textbf{Efeito} & \textbf{p (Holm)}", rows,
        nota=r"Mann--Whitney. Diferença negativa: o 5×1 erra menos. Cada família (Q4: contra o 5×2; Q5: contra a saída 3 "
             r"do 5×3) reúne as três pistas confirmatórias.", size=r"\scriptsize")

    e = res.parent.parent
    ic = pd.read_csv(e / "e1" / "rmse_sa.csv")
    cin = pd.read_csv(e / "e1b" / "rmse_beta_cinematico.csv")
    cin = cin[cin["escolhido"]]
    rows = []
    for r in ROLES:
        def icv(m, r=r):
            return num(ic[(ic["modelo"] == m) & (ic["papel"] == r)]["rmse_beta_deg"].iloc[0], 3)
        rows.append([PISTA[r], num(cin[cin["papel"] == r]["rmse_beta_deg"].iloc[0], 3), icv("T48"), icv("T19"),
                     num(rb[(rb["role"] == r) & (rb["variante"] == "A")]["mediana"].iloc[0], 3),
                     num(rb[(rb["role"] == r) & (rb["variante"] == "B_out")]["mediana"].iloc[0], 3),
                     num(r51.loc[r, "mediana"], 3)])
    tabs["referencias_beta"] = table(
        "RMSE de $\\beta$ (graus) do estimador cinemático, dos modelos de referência da IC (T48 e T19, $\\beta$ pós-calculado) "
        "e mediana dos modelos da campanha.", "tab:referencias_beta", "lcccccc",
        r"\textbf{Pista} & \textbf{Cinemático} & \textbf{IC T48} & \textbf{IC T19} & \textbf{5×2 + atan2} & "
        r"\textbf{5×3, saída 3} & \textbf{5×1}", rows,
        nota=r"cinemático: integração de $\dot\beta = a_y/\hat v_x + \dot\psi$ com $\hat v_x$ proporcional à "
             r"velocidade da roda traseira, sem realimentação de medição; sinal do termo de guinada escolhido na "
             r"pista de treino. T48 e T19 foram selecionados pela IC olhando as pistas Wang 2.1 a 8.1.",
        size=r"\footnotesize")

    # mediana só entre os modelos que contêm o termo: sobre os 28, um termo presente em menos da metade dá "0 [0; 0]"
    eb = pd.read_csv(an / "estrutura_beta.csv")
    termos = [  # (rótulo, coluna, modelos com o termo, coeficiente na equação cinemática discretizada)
        (r"$\beta$ do instante anterior (persistência)", "persistencia_beta", eb["persistencia_beta"] != 0, "1"),
        (r"aceleração lateral, $a_y$", "soma_ay", eb["usa_ay"], r"$0{,}2865/v_x$"),
        (r"taxa de guinada, $\dot\psi$", "soma_r", eb["usa_r"], r"$\pm 0{,}2865$"),
        (r"velocidade lateral estimada, $\hat v_y$", "soma_vy", eb["usa_vy"], "--"),
        ("termos não lineares (soma dos módulos)", "nao_linear_abs", eb["nao_linear_abs"] > 0, "--"),
    ]
    e51 = pd.read_csv(an / "estrutura_beta_5x1.csv")
    tem51 = {"persistencia_beta": e51["persistencia_beta"] != 0, "soma_ay": e51["usa_ay"], "soma_r": e51["usa_r"],
             "nao_linear_abs": e51["nao_linear_abs"] > 0}
    rows = []
    for rotulo, col, tem, cin in termos:
        s = eb.loc[tem, col]
        l51 = ["--", "--"]
        if col in tem51 and tem51[col].any():
            s5 = e51.loc[tem51[col], col]
            l51 = [f"{int(tem51[col].sum())} de {len(e51)}",
                   f"{num(s5.median())} [{num(s5.quantile(.25))}; {num(s5.quantile(.75))}]"]
        rows.append([rotulo, f"{int(tem.sum())} de {len(eb)}",
                     f"{num(s.median())} [{num(s.quantile(.25))}; {num(s.quantile(.75))}]", *l51, cin])
    tabs["estrutura_beta"] = table(
        "Estrutura da equação de $\\beta$ nos modelos 5×3 e 5×1: em quantos modelos cada termo aparece e a soma dos "
        "seus coeficientes (todos os atrasos somados), após a expansão algébrica dos genes.", "tab:estrutura_beta",
        "p{4.2cm}ccccc", r"\textbf{Termo} & \multicolumn{2}{c}{\textbf{5×3}} & \multicolumn{2}{c}{\textbf{5×1}} & "
        r"\textbf{Cinemática} \\ & \textbf{Modelos} & \textbf{Soma: mediana [Q1; Q3]} & \textbf{Modelos} & "
        r"\textbf{Soma: mediana [Q1; Q3]} &", rows, size=r"\footnotesize", resize=True,
        nota=r"mediana e quartis calculados apenas entre os modelos que contêm o termo. Unidades: graus por m/s² "
             r"($a_y$), graus por rad/s ($\dot\psi$) e graus por m/s ($\hat v_y$). Cinemática: coeficiente na "
             r"equação $\beta[k] = \beta[k-1] + T\,\frac{180}{\pi}\,(a_y/v_x - \dot\psi)$, com $T = 1/200$~s; o "
             r"sinal do termo de guinada depende da convenção do sensor.")

    # --- tabelas da correção do TCC (precisam de scripts/e3_referencia_corrigida_e_linear.py) --------------------
    reg = pd.read_csv(an / "erro_por_regime.csv")
    r51reg = pd.read_csv(an / "erro_por_regime_5x1.csv")
    rows = []
    for eixo, nome in (("abs_beta", r"$|\beta|$"), ("vx", r"$v_x$")):
        for q in (1, 2, 3, 4):
            s = reg[(reg["eixo"] == eixo) & (reg["quartil"] == q)].set_index("variante")["mediana"]
            c = r51reg[(r51reg["eixo"] == eixo) & (r51reg["quartil"] == q)]["mediana"].iloc[0]
            rows.append([nome if q == 1 else "", f"Q{q}", num(s["A"], 3), num(s["B_out"], 3), num(s["B_atan2"], 3),
                         num(c, 3)])
    tabs["regime"] = table(
        "RMSE de $\\beta$ (graus) por quartil de $|\\beta|$ e de $v_x$ de cada pista: mediana entre modelos e pistas confirmatórias.",
        "tab:regime", "llcccc", r"\textbf{Eixo} & \textbf{Quartil} & \textbf{5×2 + atan2} & \textbf{5×3, saída 3} & "
        r"\textbf{5×3 + atan2} & \textbf{5×1}", rows,
        nota=r"os quartis são os da própria pista (Q1 = menores valores); resultados descritivos, fora do plano de análise.")

    ex = res / "analise_extra"
    if (ex / "reavaliacao_resumo.csv").exists():
        rr = pd.read_csv(ex / "reavaliacao_resumo.csv").set_index(["role", "variante"])
        rows = []
        for r in TEST:
            for i, v in enumerate(["A", "B_out", "B_atan2", "C"]):
                x = rr.loc[(r, v)]
                rows.append([PISTA[r] if i == 0 else "", VAR[v], num(x["rmse_orig"], 3), num(x["rmse_semvies_orig"], 3),
                             num(x["rmse_corr"], 3), num(x["rmse_semvies_corr"], 3)])
        tabs["reavaliacao"] = table(
            "RMSE de $\\beta$ (graus) nas pistas confirmatórias, mediana entre modelos, contra a referência adotada e contra a "
            "referência alternativa (com o deslocamento de $v_y$ removido); com e sem o viés.", "tab:reavaliacao", "llcccc",
            r"\textbf{Pista} & \textbf{Variante} & \multicolumn{2}{c}{\textbf{Referência adotada}} & "
            r"\multicolumn{2}{c}{\textbf{Referência alternativa}} \\ & & RMSE & RMSE sem viés & RMSE & RMSE sem viés", rows,
            nota=r"deslocamentos de $v_y$ removidos: 0,31~m/s (Wang 3.1), 0,37~m/s (Wang 8.1) e 0,31~m/s (Wang 3.2).")
        lin = pd.read_csv(ex / "linear_arx.csv")
        rows = []
        for r in ROLES:
            f = lambda m, v, c, r=r: lin[(lin["modelo"] == m) & (lin["role"] == r) & (lin["variante"] == v)][c].iloc[0]  # noqa: E731
            g = lambda v, c, r=r: rb[(rb["role"] == r) & (rb["variante"] == v)][c].iloc[0]  # noqa: E731
            rows.append([PISTA[r], num(f("FIR linear 5x2", "A", "rmse_beta_orig"), 3),
                         num(f("FIR linear 5x3", "B_out", "rmse_beta_orig"), 3), num(g("A", "mediana"), 3),
                         num(g("B_out", "mediana"), 3)])
        tabs["linear"] = table(
            "RMSE de $\\beta$ (graus) de um modelo linear de mesmas entradas e atrasos, sem realimentação das saídas, e "
            "mediana dos modelos MGGP.", "tab:linear", "lcccc",
            r"\textbf{Pista} & \textbf{Linear 5×2 + atan2} & \textbf{Linear 5×3, saída 3} & \textbf{MGGP 5×2 + atan2} & "
            r"\textbf{MGGP 5×3, saída 3}", rows,
            nota=r"o modelo linear usa as entradas nos atrasos $[1, 2, 5, 10, 25, 50]$ ajustado por mínimos quadrados "
                 r"na pista de treino; a versão com realimentação das saídas divergiu na simulação livre.",
            size=r"\footnotesize", resize=True)  # sem resize a tabela passa da margem direita (manual UFLA §3.2.2)

    cu = pd.read_csv(an / "custo_treinamento.csv").set_index("arm")
    rows = [[{"5x1": "5×1", "5x2": "5×2", "5x3": "5×3"}[a], str(int(cu.loc[a, "n"])), num(cu.loc[a, "mediana_h"], 1),
             f"[{num(cu.loc[a, 'q1_h'], 1)}; {num(cu.loc[a, 'q3_h'], 1)}]"] for a in ["5x2", "5x3", "5x1"]]
    tabs["custo_treinamento"] = table(
        "Tempo de treinamento por modelo aprovado (horas): mediana e intervalo interquartil.", "tab:custo_treinamento",
        "lccc", r"\textbf{Grupo} & \textbf{Modelos} & \textbf{Mediana [h]} & \textbf{[Q1; Q3] [h]}", rows,
        nota=r"o tempo depende da carga e do número de processos simultâneos de cada campanha; compare a ordem de grandeza.")

    for k, v in tabs.items():
        (out / f"{k}.tex").write_text(v, encoding="utf-8")
        print("  ", out / f"{k}.tex")


if __name__ == "__main__":
    main()
