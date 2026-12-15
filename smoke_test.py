"""Small fresh integrations to exercise every numerical kernel,
not reported benchmarks.
"""

import os
import sys
import tempfile
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / x) for x in ("code", "audit", "b91", "b91_final")]
os.chdir(ROOT / "code")

import numpy as np

import ablation_B4 as A
import porous_medium_B5 as P
import e6_workprec_lib as E
import euler2d as E2
from poly import run as polyrun
from generate_references import make
from run_final import ref

R = A.R

# 1D and 2D reference generator recipes, deliberately on tiny grids.
for name, n, sigma in [("sod", 32, 0.5), ("shu_osher", 32, 0.5), ("riemann", 12, 0.9)]:
    y, nf = make(name, n, sigma)
    assert np.isfinite(y).all() and nf > 0
    print("reference smoke", name, n, nf)

# Stagewise kernels on small semidiscrete systems.
f, u, T, _, exact, extract, _, _, _ = A.smooth(16)

for method in ("rk", "hb", "lmm", "poly85", "poly105"):
    if method == "rk":
        v, s = R.run_rk_c(f, u, T, 0.9)
    elif method == "hb":
        v, s = R.run_hb_c(f, u, T, 0.9, A.TAB)
    elif method == "lmm":
        v, s = R.run_lmm_c(f, u, T, 0.9, sorted(A.TAB))
    else:
        v, s = polyrun(
            f, u, T, 0.9, 8 if method == "poly85" else 10, policy="smooth", growth=1.02
        )

    assert np.isfinite(v).all() and s["violations"] == 0 and abs(s["t_end"] - T) < 1e-12
    print("advection smoke", method, s["nf"])

r, m = P.reference(16, "smooth")
z, v = P.run(16, "smooth", 0.9, "vss", r)
assert z["violations"] == 0
print("PME smoke", z["nf"])

# Cross-check the advection reference from freshly generated inputs.
with tempfile.TemporaryDirectory() as d:
    ref(32, Path(d))
print("PASS fresh numerical smoke tests")
