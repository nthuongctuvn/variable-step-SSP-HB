"""Compute temporal and total errors for ratio-set sensitivity."""

import sys
import json
import shutil
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "b94"
sys.path.insert(0, str(ROOT / "b91_final"))

import run_final as F

import numpy as np

refs = P / "references"
refs.mkdir(exist_ok=True)
z = np.load(P / "solutions.npz")
rows = []
for n in (50, 100, 200):
    m = F.ref(n, refs)
    r = np.load(refs / f"reference_{n}.npz")
    mol, exact = r["mol"], r["exact"]
    l1 = lambda v: float(np.mean(np.abs(v)))
    space = l1(mol - exact)

    for q in ("Q3", "Q5", "Q7", "Q12"):
        y = z[f"smooth{n}_0.9_{q}"][:-1]
        et = l1(y - mol)
        ea = l1(y - exact)

        rows.append(
            dict(
                N=n,
                table=q,
                space_error=space,
                time_error=et,
                total_error=ea,
                cancellation_index=1 - ea / (space + et),
                resolution=m["heuristic_L1_resolution"],
            )
        )

with (P / "advection_temporal.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)

print("PASS 12 temporal-error diagnostics")
