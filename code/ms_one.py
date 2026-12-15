"""One seeded optimization run for a stage--ratio pair.

usage: python3 ms_one.py s q seed   ->  ms/s{s}_q{q}_seed{seed}.json
    (certified C and raw weights u)

The random seed depends on stage count, ratio, and seed index.
"""

import json
import os
import sys
import time

import numpy as np

import msrk_so as MS

s, q, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
os.makedirs("ms", exist_ok=True)
fn = f"ms/s{s}_q{q}_seed{seed}.json"
M = MS.MSRKSO(2, s, 5)
MS._prep(M)
t0 = time.time()
rng = np.random.default_rng(10000 * s + 1000 * int(8 * q) + seed)
u0 = rng.uniform(0, 1, M.nvar) ** 3
r, u = None, None

for frac in (0.25, 0.12, 0.05):
    r, u = MS.best_r(M, np.array([1 / q]), u0, frac * s, float(s), tol=2e-5)
    if r is not None:
        break

C = None if r is None else float(M.certified_C(MS.z_from_u(M, u, r)))

json.dump(
    dict(
        s=s,
        q=q,
        seed=seed,
        r=r,
        C=C,
        u=None if u is None else np.asarray(u).tolist(),
        seconds=round(time.time() - t0, 1),
    ),
    open(fn, "w"),
)
print(f"s={s} q={q} seed={seed}: C={C} [{time.time() - t0:.0f}s]")
