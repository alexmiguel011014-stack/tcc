# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.2.6", "pandas==2.3.3", "scipy>=1.13", "sympy>=1.13"]
# ///
"""Exploratory analysis of the 5x1 group (MISO: beta is the ONLY evolved output; no vx/vy), added after the registered
plan. It never changes the confirmatory families Q1-Q3 of E2_analise_beta.ipynb.

    uv run scripts/analise_5x1.py --results D:/ProjetosPessoais/TCC/results/e2/t48

Variant C = the beta output of the 5x1 models (degrees). The MISO free-run returns the whole track with the first
lagMax+1 samples copied from the reference (initial condition); they are dropped, as 5x2/5x3 do (the training
report keeps them, so its 5x1 RMSE is ~0.3-1 % lower than the one computed here). Same RMSE definition as the notebook (wrapped angular
difference vs. beta = atan2(vy, vx) of the measured pair, which is what the 5x1 yd already holds).
Exploratory families (Holm over the 3 confirmatory tracks, within each family; alpha = 0.05, bilateral):
    Q4: C vs A        (evolve beta alone vs. compute it from the 5x2 velocities)
    Q5: C vs B_out    (evolve beta alone vs. evolve it jointly with vx, vy in the 5x3)
Writes <results>/analise/{por_modelo_beta_5x1,resumo_5x1,testes_5x1,custo_treinamento,estrutura_beta_5x1}.csv.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inspect_equations as ie  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROLES = ["train", "val", "testA", "testB", "testC"]
TEST = ["testA", "testB", "testC"]
LIM = 1e4
N_BOOT = 10_000


def dif_ang(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    aj, cur = np.empty(len(p)), 0.0
    for i, j in enumerate(o):
        cur = max(cur, (len(p) - i) * p[j])
        aj[j] = min(1.0, cur)
    return aj


def rotulo_delta(d):
    d = abs(d)
    return "desprezível" if d < 0.147 else "pequeno" if d < 0.33 else "médio" if d < 0.474 else "grande"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results/e2/t48")
    a = ap.parse_args()
    res = Path(a.results)
    out = res / "analise"
    rel = pd.read_csv(res / "5x1" / "relatorio_validacao_rmse.csv")
    okmap = rel.set_index(["Modelo", "Papel"])["ok"].astype(bool)
    led = pd.read_csv(res / "5x1" / "attempts.csv")
    modelos = sorted(led[led["status"] == "approved"]["model"].unique(), key=lambda m: int(m.rsplit("_", 1)[1]))
    z2 = np.load(res / "5x2" / "predictions" / "modelo_rmse_1.npz")
    b_ref = {r: np.degrees(np.arctan2(z2[f"{r}_yd"][:, 1], z2[f"{r}_yd"][:, 0])) for r in ROLES}

    rows, dref = [], 0.0
    for m in modelos:
        z = np.load(res / "5x1" / "predictions" / f"{m}.npz")
        # o free-run MISO devolve a pista inteira, com as primeiras lagMax+1 amostras copiadas da referência
        # (condição inicial); 5x2 e 5x3 descartam esse trecho. Descartamos o mesmo aqui, para comparar iguais.
        i0 = int(np.argmax(np.abs(z["train_yd"][:, 0] - z["train_yp"][:, 0]) > 1e-9))
        for r in ROLES:
            yd, yp = z[f"{r}_yd"][i0:, 0], z[f"{r}_yp"][i0:, 0]
            n = len(yd)
            k = min(n, len(b_ref[r]))                                      # janelas de tamanhos diferentes: compara o fim
            dref = max(dref, float(np.abs(yd[-k:] - b_ref[r][-k:]).max()))      # yd do 5x1 tem de ser o β de referência
            ok = bool(okmap[(m, r)])
            lin = {"arm": "5x1", "modelo": m, "role": r, "ok": ok, "variante": "C"}
            if ok:
                e = dif_ang(yp, yd)
                sse, sst = float(np.sum(e**2)), float(np.sum((yd - yd.mean()) ** 2))
                lin.update(rmse=float(np.sqrt(np.mean(e**2))), bias=float(e.mean()), mae=float(np.abs(e).mean()),
                           p95=float(np.percentile(np.abs(e), 95)), r2=1 - sse / sst)
            rows.append(lin)
    por = pd.DataFrame(rows)
    print(f"{len(modelos)} modelos 5x1 · máx |yd(5x1) − β de referência| = {dref:.2e} graus")
    assert dref < 1e-6, "o yd do 5x1 não é o β de referência: unidade/definição mudou?"
    por.to_csv(out / "por_modelo_beta_5x1.csv", index=False)

    # erro por regime (quartis da própria pista de |β| e de v_x, como no notebook); v_x vem do yd do 5x2 (mesmo ensaio)
    vx_ref = {r: z2[f"{r}_yd"][:, 0] for r in ROLES}
    reg = []
    for m in modelos:
        z = np.load(res / "5x1" / "predictions" / f"{m}.npz")
        i0 = int(np.argmax(np.abs(z["train_yd"][:, 0] - z["train_yp"][:, 0]) > 1e-9))
        for r in TEST:
            if not bool(okmap[(m, r)]):
                continue
            yd, yp = z[f"{r}_yd"][i0:, 0], z[f"{r}_yp"][i0:, 0]
            e = dif_ang(yp, yd)
            k = min(len(yd), len(vx_ref[r]))
            for eixo, sinal in (("abs_beta", np.abs(yd[-k:])), ("vx", vx_ref[r][-k:])):
                q = np.digitize(sinal, np.quantile(sinal, [0.25, 0.5, 0.75]))
                for qi in range(4):
                    mk = q == qi
                    if mk.any():
                        reg.append({"modelo": m, "role": r, "eixo": eixo, "quartil": qi + 1,
                                    "rmse": float(np.sqrt(np.mean(e[-k:][mk] ** 2)))})
    reg = pd.DataFrame(reg).groupby(["eixo", "quartil"])["rmse"].agg(
        n="count", mediana="median", q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75)).reset_index()
    reg["variante"] = "C"
    reg.to_csv(out / "erro_por_regime_5x1.csv", index=False)

    ok_ = por[por["ok"]]
    resumo = (ok_.groupby("role")["rmse"].agg(n="count", mediana="median", q1=lambda x: x.quantile(.25),
                                              q3=lambda x: x.quantile(.75), media="mean", dp="std")
              .reindex(ROLES).reset_index())
    resumo.to_csv(out / "resumo_5x1.csv", index=False)
    print(resumo.to_string(index=False))

    # testes exploratórios contra A e B_out (os dados dessas variantes vêm da análise principal)
    pb = pd.read_csv(out / "por_modelo_beta.csv")
    pb = pb[pb["ok"]]
    rng = np.random.default_rng(0)
    tests = []
    for fam, g2 in (("Q4", "A"), ("Q5", "B_out")):
        for role in ROLES:
            x = ok_[ok_["role"] == role]["rmse"].to_numpy()
            y = pb[(pb["role"] == role) & (pb["variante"] == g2)]["rmse"].to_numpy()
            u = stats.mannwhitneyu(x, y, alternative="two-sided")
            boot = (np.median(x[rng.integers(0, len(x), (N_BOOT, len(x)))], axis=1)
                    - np.median(y[rng.integers(0, len(y), (N_BOOT, len(y)))], axis=1))
            tests.append({"familia": fam, "g1": "C", "g2": g2, "pista": role, "n1": len(x), "n2": len(y),
                          "mediana_g1": np.median(x), "mediana_g2": np.median(y),
                          "dif_mediana": np.median(x) - np.median(y), "ic95_inf": np.percentile(boot, 2.5),
                          "ic95_sup": np.percentile(boot, 97.5), "efeito": 2 * u.statistic / (len(x) * len(y)) - 1,
                          "p": u.pvalue, "confirmatorio": role in TEST})
    t = pd.DataFrame(tests)
    t["p_holm"] = np.nan
    for fam in ("Q4", "Q5"):
        idx = t.index[(t.familia == fam) & t.confirmatorio]
        t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"])
    t["significativo"] = t["p_holm"] < 0.05
    t["efeito_rotulo"] = [rotulo_delta(e) for e in t["efeito"]]
    t.to_csv(out / "testes_5x1.csv", index=False)
    pd.options.display.float_format = "{:.4f}".format
    pd.options.display.width = 220
    print(t.drop(columns=["confirmatorio"]).to_string(index=False))

    # custo de treinamento por tentativa aprovada (s): ATENÇÃO, máquinas e cargas diferentes entre os grupos
    custo = []
    for arm in ("5x1", "5x2", "5x3"):
        l = pd.read_csv(res / arm / "attempts.csv")
        l = l[l["status"] == "approved"]
        custo.append({"arm": arm, "n": len(l), "mediana_h": l["seconds"].median() / 3600,
                      "q1_h": l["seconds"].quantile(.25) / 3600, "q3_h": l["seconds"].quantile(.75) / 3600})
    custo = pd.DataFrame(custo)
    custo.to_csv(out / "custo_treinamento.csv", index=False)
    print(custo.to_string(index=False))

    # estrutura da equação de β do 5x1 (y1 = β): persistência, a_y, ψ̇, ...
    ie.NAMES["y1"] = "beta"
    est = []
    for m in modelos:
        att = int(led[led["model"] == m]["attempt"].iloc[0])
        head, _, tail = (res / "5x1" / "attempts" / f"attempt_{att:03d}" / "equation.txt").read_text(
            encoding="utf-8").partition("theta:")
        genes = [t.strip() for t in head.strip().splitlines() if t.strip()]           # formato MISO: sem "Output k:"
        theta = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", tail)]
        assert len(genes) == len(theta), (m, len(genes), len(theta))
        lin_, nonlin, _ = ie.linear_sums(genes, theta)
        est.append({"modelo": m, "attempt": att, "persistencia_beta": lin_.get("beta", 0.0),
                    "soma_ay": lin_.get("ay", 0.0), "soma_r": lin_.get("r", 0.0), "nao_linear_abs": nonlin,
                    "usa_ay": "ay" in lin_, "usa_r": "r" in lin_})
    est = pd.DataFrame(est)
    est.to_csv(out / "estrutura_beta_5x1.csv", index=False)
    print(est.drop(columns=["modelo"]).describe().T[["count", "mean", "50%"]].to_string())


if __name__ == "__main__":
    main()
