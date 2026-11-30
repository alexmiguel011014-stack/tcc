# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.2.6", "pandas==2.3.3"]
# ///
"""Complementary metric: R^2 per model x track x quantity, next to the RMSE, from the saved Free-Run predictions.

    uv run scripts/calcular_r2.py --results D:/ProjetosPessoais/TCC/results/e2/t48

reads  <results>/{5x2,5x3}/predictions/*.npz and <results>/analise/por_modelo_vel.csv (the `ok` flags)
writes <results>/analise/r2_por_modelo.csv  (columns: arm, modelo, role, ok, grandeza, rmse, r2)

R^2 = 1 - sum((y - yhat)^2) / sum((y - mean(y))^2), over the samples of the track. Quantities: vx, vy (m/s) and the
three beta variants of the analysis (A = atan2 of the 5x2 velocities; B_out = 3rd output of the 5x3; B_atan2 = atan2 of
the 5x3 velocities), in degrees. For beta, the error is the wrapped angular difference, as in E2_analise_beta.ipynb.
This is a complement to the registered RMSE analysis; it feeds descriptive tables only (no hypothesis tests).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROLES = ["train", "val", "testA", "testB", "testC"]


def beta_deg(vy, vx):
    return np.degrees(np.arctan2(vy, vx))


def dif_ang(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def r2_rmse(y, e):
    sse = float(np.sum(np.square(e)))
    sst = float(np.sum(np.square(y - y.mean())))
    return float(np.sqrt(sse / len(y))), (1.0 - sse / sst) if sst > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results/e2/t48")
    a = ap.parse_args()
    res = Path(a.results)
    ok = pd.read_csv(res / "analise" / "por_modelo_vel.csv").set_index(["arm", "modelo", "role"])["ok"].astype(bool)
    rows = []
    ok5 = pd.read_csv(res / "analise" / "por_modelo_beta_5x1.csv").set_index(["arm", "modelo", "role"])["ok"].astype(bool)
    ok = pd.concat([ok, ok5])
    for arm in ["5x2", "5x3", "5x1"]:
        for npz in sorted((res / arm / "predictions").glob("*.npz")):
            z = np.load(npz, allow_pickle=False)
            # 5x1 (MISO): o free-run devolve a pista inteira, com as primeiras lagMax+1 amostras copiadas da referência
            i0 = int(np.argmax(np.abs(z["train_yd"][:, 0] - z["train_yp"][:, 0]) > 1e-9)) if arm == "5x1" else 0
            for role in ROLES:
                base = {"arm": arm, "modelo": npz.stem, "role": role, "ok": bool(ok.get((arm, npz.stem, role), False))}
                if not base["ok"]:
                    continue
                yd, yp = z[f"{role}_yd"][i0:], z[f"{role}_yp"][i0:]
                if arm == "5x1":
                    r, r2 = r2_rmse(yd[:, 0], dif_ang(yp[:, 0], yd[:, 0]))
                    rows.append({**base, "grandeza": "beta_C", "rmse": r, "r2": r2})
                    continue
                vxd, vyd = yd[:, 0], yd[:, 1]
                b_true = beta_deg(vyd, vxd)
                for nome, y, e in [("vx", vxd, vxd - yp[:, 0]), ("vy", vyd, vyd - yp[:, 1])]:
                    r, r2 = r2_rmse(y, e)
                    rows.append({**base, "grandeza": nome, "rmse": r, "r2": r2})
                preds = {"A": beta_deg(yp[:, 1], yp[:, 0])} if arm == "5x2" else \
                    {"B_out": yp[:, 2], "B_atan2": beta_deg(yp[:, 1], yp[:, 0])}
                for v, bh in preds.items():
                    r, r2 = r2_rmse(b_true, dif_ang(bh, b_true))
                    rows.append({**base, "grandeza": f"beta_{v}", "rmse": r, "r2": r2})
    df = pd.DataFrame(rows)
    out = res / "analise" / "r2_por_modelo.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} linhas -> {out}")
    print(df.groupby(["grandeza", "role"])[["rmse", "r2"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
