"""Regenerate the numerical reference states used in the manuscript."""

import argparse
import os
import sys
import json
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))

import numpy as np

import phase4 as P
import e6_workprec_lib as E
import euler2d as E2
import reference_rk as RK


def make(name, n, sigma):
    if name == "riemann":
        S, u, T = E2.setup(name, n)
        y, st = RK.run_rk_c(S.Fa, u, T, sigma)
    else:
        u, T, (f, d) = E.setup(name, n)
        y, st = P.run_rk(f, u, T, d, sigma)
    assert np.isfinite(y).all()
    return y[0], st["nf"]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument(
        "problem",
        nargs="?",
        choices=["sod", "shu_osher", "riemann", "all"],
        default="all",
    )
    a = a.parse_args()
    out = ROOT / "references"
    out.mkdir(exist_ok=True)
    conf = json.loads((ROOT / "configs/experiment_plan.json").read_text())["reference"]

    for name, setup in conf.items():
        if a.problem not in ("all", name):
            continue

        p = out / (("e8_ref_" if name == "riemann" else "e6_ref_") + name + ".npy")
        if p.exists():
            arr = np.load(p)
            assert (
                arr.shape
                == ((setup["N"], setup["N"]) if name == "riemann" else (setup["N"],))
                and np.isfinite(arr).all()
            )
            continue

        y, nf = make(name, setup["N"], setup["sigma"])
        temp = p.with_suffix(".tmp.npy")
        np.save(temp, y)
        temp.replace(p)
        print(name, y.shape, nf, flush=True)
