import sys
import json
import csv
import zipfile
import hashlib
import platform
import os

for k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[k] = "1"

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "audit"))

import ablation_B4 as A
import porous_medium_B5 as B
import msrk_so as MS

import scipy

from functools import partial

OUT = ROOT / "b94"
Q = {
    "Q3": [0.9375, 1, 1.0625],
    "Q5": [0.875, 0.9375, 1, 1.0625, 1.125],
    "Q7": [0.5, 0.875, 0.9375, 1, 1.0625, 1.125, 2],
    "Q12": sorted(A.TAB),
}


def main():
    rows = []
    traces = {}
    solutions = {}
    fields = np.load(ROOT / "audit/B5_fields.npz")
    old4 = json.load(open(ROOT / "audit/ablation_B4.json"))
    old5 = json.load(open(ROOT / "audit/B5_results.json"))

    cases = (
        [(f"smooth{n}", lambda n=n: A.smooth(n)) for n in (50, 100, 200)]
        + [
            ("burgers200", A.burgers),
            ("jump_up200", lambda: A.jump(True)),
            ("jump_down200", lambda: A.jump(False)),
            ("sod400", lambda: A.euler("sod")),
        ]
        + [(f"pme{n}", n) for n in (32, 64, 128)]
    )

    for name, maker in cases:
        for sigma in (
            (0.9, 1.0)
            if name.startswith("jump") or name.startswith("burgers")
            else (0.9,)
        ):
            for label, qs in Q.items():
                tab = A.P.HBTable({q: A.TAB[q] for q in qs})
                tab.canonical = {q: A.TAB.canonical[q] for q in qs}
                tr = []
                p = None
                if isinstance(maker, int):
                    p = B.PME(maker, "smooth")
                    f, u, T, ref, extract, mon = (
                        p.Fa,
                        p.u0,
                        B.T,
                        fields[f"reference_smooth_{maker}"],
                        lambda y: y,
                        p.monitor,
                    )
                else:
                    f, u, T, _, ref, extract, TV, _, _ = maker()
                    mon = None
                    if name == "burgers200":
                        if label == "Q3":
                            br, _ = A.R.run_rk_c(f, u, T, 0.0125)
                        ref = br

                tv0 = tvmax = None
                minrho = minp = None
                if not p and TV is not None:
                    tv0 = TV(u)
                    tvmax = tv0

                    def mon(v):
                        nonlocal tvmax
                        tvmax = max(tvmax, TV(v))

                if name == "sod400":

                    def mon(v):
                        nonlocal minrho, minp
                        rho, _, pres = A.E.prim(v)
                        a, b = float(rho.min()), float(pres.min())
                        minrho = a if minrho is None else min(a, minrho)
                        minp = b if minp is None else min(b, minp)

                y, st = A.R.run_hb_c(f, u, T, sigma, tab, monitor=mon, trace=tr)
                if tv0 is not None:
                    assert tvmax <= tv0 * (1 + 1e-10)
                if name == "sod400":
                    assert minrho > 0 and minp > 0
                solutions[f"{name}_{sigma}_{label}"] = y.copy()
                assert (
                    st["violations"] == 0
                    and np.isfinite(y).all()
                    and abs(st["t_end"] - T) < 1e-12
                )
                assert (
                    len(tr) == st["accepted_steps"]
                    and sum(st["q_hist"].values()) == st["steps"]
                )
                if p:
                    assert p.mn >= 0 and p.drift < 1e-10 and p.mx <= p.M + 1e-11
                err = float(np.mean(abs(extract(y) - ref))) if ref is not None else None

                row = dict(
                    case=name,
                    sigma=sigma,
                    table=label,
                    rhs=st["nf"],
                    hb=st["steps"],
                    rk=st["rk_steps"],
                    restart=st["restarts"],
                    terminal=st["terminal_steps"],
                    reject=st["rejected"],
                    nonunit=sum(v for k, v in st["q_hist"].items() if float(k) != 1),
                    error=err,
                    violations=st["violations"],
                    tv0=tv0,
                    tvmax=tvmax,
                    minrho=minrho,
                    minp=minp,
                    evaluated_min=p.mn if p else None,
                    evaluated_mass_drift=p.drift if p else None,
                    archived_rhs=None,
                    archived_error_delta=None,
                )
                if label == "Q12":
                    old = (
                        old5["runs"][f"smooth_{maker}_s{sigma}_vss"]
                        if p
                        else old4["cases"][f"{name}_s{sigma}"]["methods"]["vss"]
                    )
                    assert old["nf"] == st["nf"], (name, sigma, old["nf"], st["nf"])
                    assert abs(old["err_L1"] - err) < 1e-12
                    row.update(
                        archived_rhs=old["nf"],
                        archived_error_delta=abs(old["err_L1"] - err),
                    )

                rows.append(row)
                traces[f"{name}_{sigma}_{label}"] = tr
                print(row, flush=True)

    with open(OUT / "ablation.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

    (OUT / "traces.json").write_text(json.dumps(traces, allow_nan=False))
    np.savez_compressed(OUT / "solutions.npz", **solutions)

    (OUT / "protocol.json").write_text(
        json.dumps(
            dict(
                tables=Q,
                python=platform.python_version(),
                numpy=np.__version__,
                scipy=scipy.__version__,
                n_runs=len(rows),
                input_sha256={
                    p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                    for p in [
                        "code/cert_runners.py",
                        "configs/table_k2_s78_p5_mix.json",
                        "code/msrk_so.py",
                        "audit/ablation_B4.py",
                        "audit/porous_medium_B5.py",
                        "audit/B5_fields.npz",
                        "audit/B5_results.json",
                        "audit/ablation_B4.json",
                    ]
                },
            ),
            indent=2,
        )
    )


def summarize_multistart():
    work = ROOT / "optimization_runs"
    runs = [json.loads(p.read_text()) for p in sorted((work / "ms").glob("*.json"))]
    summary = json.loads((work / "multistart_summary.json").read_text())
    assert len(runs) == 96 and len({(r["s"], r["q"], r["seed"]) for r in runs}) == 96
    ms = []
    checks = []

    for r in runs:
        if r["C"] is None:
            continue

        M = MS.MSRKSO(2, r["s"], 5)
        z = MS.z_from_u(M, np.asarray(r["u"]), r["r"])
        order = float(np.max(np.abs(M.residuals(z, np.array([1 / r["q"]])))))
        row = float(np.max(np.abs(M.rowsum(z))))
        C = float(M.certified_C(z))

        checks.append(
            dict(
                s=r["s"],
                q=r["q"],
                seed=r["seed"],
                r=r["r"],
                C_reported=r["C"],
                C_recomputed=C,
                C_delta=abs(C - r["C"]),
                order_residual=order,
                row_residual=row,
                minimum_weight=float(np.min(z[:-1])),
            )
        )
        assert (
            order < 1.01e-11
            and row < 1e-14
            and abs(C - r["C"]) < 1e-7
            and min(z[:-1]) >= 0
        )

    with open(OUT / "multistart_checks.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=checks[0])
        w.writeheader()
        w.writerows(checks)

    for k, v in summary.items():
        s, q = k.split("_")
        a = [r for r in runs if r["s"] == int(s[1:]) and r["q"] == float(q[1:])]
        c = np.array([r["C"] for r in a if r["C"] is not None])
        assert len(a) == 16

        ms.append(
            dict(
                s=int(s[1:]),
                q=float(q[1:]),
                starts=len(a),
                returned=len(c),
                min=c.min(),
                median=np.median(c),
                max=c.max(),
                std=c.std(),
                continuation=v["C_table"],
                polished=v["C_polished"],
                replaced=v["replaced"],
                gain_pct=100 * (max(v["C_table"], v["C_polished"]) / v["C_table"] - 1),
            )
        )

    with open(OUT / "multistart.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=ms[0])
        w.writeheader()
        w.writerows(ms)

    (OUT / "multistart_raw.json").write_text(json.dumps(runs))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "multistart":
        summarize_multistart()
    else:
        main()
