"""Hyperbolic benchmarks and safety-factor sensitivity."""

import os
import sys
import json
import time
import hashlib
import platform
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed

import ablation_B4 as B

import numpy as np
import scipy

import euler2d as E2

R = B.R
ROOT = B.ROOT
TAB = B.TAB
OUT = ROOT / "audit/B6_runs"
OUT.mkdir(exist_ok=True)


def setup(name, n):
    if name == "smooth":
        return B.smooth(n)
    if name in ("sod", "shu_osher"):
        return B.euler(name)
    if name in ("r123", "leblanc", "sedov"):
        return B.pp(name, n)
    if name == "jump_up":
        return B.jump(True)
    if name == "jump_down":
        return B.jump(False)

    S, u, T = E2.setup(name, n)
    if name == "vortex":
        ref = E2.vortex_state(n, T)[0]
    else:
        r = np.load(ROOT / "references/e8_ref_riemann.npy")
        m = 480 // n
        v = r.reshape(n, m, n, m)
        ref = 0.25 * (
            v[:, m // 2 - 1, :, m // 2 - 1]
            + v[:, m // 2, :, m // 2 - 1]
            + v[:, m // 2 - 1, :, m // 2]
            + v[:, m // 2, :, m // 2]
        )

    return (
        S.Fa,
        u,
        T,
        None,
        ref,
        lambda y: y[0],
        None,
        "analytic or fine-grid RK reference",
        None,
    )


def run(task):
    name, n, sg, m = task
    p = OUT / f"{name}_{n}_{sg}_{m}.json"
    if p.exists():
        old = json.loads(p.read_text())
        if "failure" not in old:
            return old

    rec = dict(
        case=name,
        N=n,
        sigma=sg,
        method=m,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        controller_sha256=hashlib.sha256(Path(R.__file__).read_bytes()).hexdigest(),
        table_sha256=hashlib.sha256(
            (ROOT / "configs/table_k2_s78_p5_mix.json").read_bytes()
        ).hexdigest(),
    )

    try:
        f, u, T, _, ref, extract, TV, refkind, _ = setup(name, n)
        tvmax = TV(u) if TV else None

        def mon(y):
            nonlocal tvmax
            if TV:
                tvmax = max(tvmax, TV(y))

        t = time.process_time()
        if m == "rk":
            y, st = R.run_rk_c(f, u, T, sg, monitor=mon)
        elif m == "hb":
            y, st = R.run_hb_c(f, u, T, sg, TAB, monitor=mon)
        else:
            y, st = R.run_lmm_c(f, u, T, sg, sorted(TAB), monitor=mon)

        rec.update({k: v for k, v in st.items() if k != "after_step"})

        rec.update(
            cpu_s=time.process_time() - t,
            error_mean=(
                float(np.mean(abs(extract(y) - ref))) if ref is not None else None
            ),
            reference=refkind,
            finite=bool(np.all(np.isfinite(y))),
            tvmax=tvmax,
        )
        if name in ("r123", "leblanc", "sedov"):
            S = f.__self__
            rec.update(min_rho=float(S.stats["min_rho"]), min_p=float(S.stats["min_p"]))
            assert rec["min_rho"] > 0 and rec["min_p"] > 0

        assert rec["finite"] and abs(st["t_end"] - T) < 1e-12
        if m != "lmm":
            assert st["violations"] == 0
    except Exception as ex:
        rec["failure"] = repr(ex)

    p.write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")

    return rec


if __name__ == "__main__":
    tasks = [
        (name, n, 0.9, m)
        for name, n in [
            ("smooth", 50),
            ("smooth", 100),
            ("smooth", 200),
            ("smooth", 400),
            ("sod", 400),
            ("shu_osher", 400),
            ("vortex", 40),
            ("riemann", 60),
            ("r123", 200),
        ]
        for m in ("rk", "hb", "lmm")
    ]
    tasks += [
        ("sod", 400, sg, m)
        for sg in (0.8, 0.85, 0.95, 0.98, 1.0)
        for m in ("rk", "hb", "lmm")
    ]
    tasks += [
        (name, 200, 1.0, m)
        for name in ("jump_up", "jump_down")
        for m in ("rk", "hb", "lmm")
    ]
    tasks += [
        (name, n, 0.9, m)
        for name, n in [("leblanc", 800), ("sedov", 201)]
        for m in ("rk", "hb")
    ]
    if len(sys.argv) > 1:
        tasks = [t for t in tasks if t[0] in sys.argv[1:]]

    with ProcessPoolExecutor(
        max_workers=int(os.environ.get("HBSSP_JOBS", "4"))
    ) as pool:
        for fut in as_completed([pool.submit(run, t) for t in tasks]):
            r = fut.result()
            assert "failure" not in r, r

            print(
                r["case"],
                r["N"],
                r["sigma"],
                r["method"],
                r.get("nf"),
                r.get("error_mean"),
                r.get("failure"),
                flush=True,
            )
