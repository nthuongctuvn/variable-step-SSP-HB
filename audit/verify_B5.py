"""Independent checks of FE bounds and capped reference integrations."""

import json
from fractions import Fraction as F

import numpy as np
from scipy.integrate import solve_ivp

from porous_medium_B5 import ROOT, PME, T

rng = np.random.default_rng(20261211)

for i in range(100):
    n = 8
    p = PME(n, "smooth")
    u = rng.integers(0, 101, n)
    u[0] = 0
    u[1] = 100
    v = list(map(lambda x: F(int(x), 100), u))
    M = max(v)
    d = F(1, n * n) / (4 * M)
    w = [
        v[j] + d * n * n * (v[(j - 1) % n] ** 2 - 2 * v[j] ** 2 + v[(j + 1) % n] ** 2)
        for j in range(n)
    ]
    assert min(w) >= min(v) and max(w) <= M and sum(w) == sum(v)

print("100 exact-rational FE boundary tests PASS")
a = ROOT / "audit"
old = np.load(a / "B5_fields.npz", allow_pickle=False)
out = {}

for n, profile in ((32, "smooth"), (64, "smooth"), (128, "smooth"), (64, "vacuum")):
    p = PME(n, profile)
    key = f"{profile}_{n}"

    r = solve_ivp(
        p.raw,
        (0, T),
        p.u0,
        method="DOP853",
        rtol=2.3e-14,
        atol=3e-16,
        max_step=4 * p.bound(p.u0),
    )
    assert r.success
    d = abs(r.y[:, -1] - old["reference_" + key])
    out[key] = {
        "nf": r.nfev,
        "L1_difference": float(d.mean()),
        "Linf_difference": float(d.max()),
    }
    print(key, out[key], flush=True)

(a / "B5_reference_check.json").write_text(json.dumps(out, indent=2) + "\n")
