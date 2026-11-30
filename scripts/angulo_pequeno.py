# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.2.6", "pandas==2.3.3", "openpyxl>=3.1"]
# ///
"""Small-angle check behind referencial.tex §2.2: how far β ≈ vy/vx strays from atan2(vy, vx) on each track.

Prints aggregated statistics only (no dataset rows). β := atan2(col 17, col 18), as everywhere in this repo.

    uv run scripts/angulo_pequeno.py --data D:/ProjetosPessoais/TCC/Database
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
TRACKS = {"wang21": "Wang 2.1 (treino)", "wang22": "Wang 2.2 (validação)", "wang31": "Wang 3.1 (teste A)",
          "wang81": "Wang 8.1 (teste B)", "wang32": "Wang 3.2 (teste C)"}
VX_MIN = 1.0  # below this β loses physical meaning; the kinematic estimator holds there too


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(ROOT / "Database"))
    data = Path(ap.parse_args().data)
    rows = []
    for name, label in TRACKS.items():
        df = pd.read_excel(data / f"{name}dv_bic_MGGP.xlsx", header=None, usecols=[17, 18])
        vy, vx = df[17].to_numpy(float), df[18].to_numpy(float)
        ok = vx > VX_MIN
        exact = np.degrees(np.arctan2(vy[ok], vx[ok]))
        err = np.abs(np.degrees(vy[ok] / vx[ok]) - exact)
        rows.append({
            "pista": label, "amostras": len(vx),
            "vx<1 m/s (%)": 100 * np.mean(vx < VX_MIN), "vx<3 m/s (%)": 100 * np.mean(vx < 3),
            "max|β| (°)": np.abs(exact).max(), "|β|>10° (%)": 100 * np.mean(np.abs(exact) > 10),
            "erro máx vy/vx (°)": err.max(), "erro p99 (°)": np.percentile(err, 99),
        })
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(pd.DataFrame(rows).set_index("pista").round(3).to_string())


if __name__ == "__main__":
    main()
