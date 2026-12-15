"""Polynomial multistep benchmarks; parallel sweeps and serial timing."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import traceback
import warnings
import statistics
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "audit"), str(ROOT / "code")]

import numpy as np
import scipy
from scipy.optimize import OptimizeWarning

import ablation_B4 as B
import porous_medium_B5 as P
import e6_workprec_lib as E
import poly

R = B.R
METHODS = ("rk", "hb", "lmm", "poly85", "poly105")
SENS_METHODS = tuple(
    f"poly{k}_{variant}" for k in (85, 105) for variant in ("g101", "g1035", "greedy")
)
warnings.filterwarnings(
    "ignore", message="Unrecognized options detected:.*", category=OptimizeWarning
)
CASES = (
    [("smooth", n) for n in (50, 100, 200, 400)]
    + [("pme", n) for n in (32, 64, 128)]
    + [("sod", n) for n in (400, 800)]
)


def setup(case, n):
    if case == "smooth":
        f, u, T, _, ref, extract, _, kind, _ = B.smooth(n)
        return f, u, T, ref, extract, kind
    if case == "pme":
        p = P.PME(n, "smooth")
        with np.load(ROOT / "audit/B5_fields.npz", allow_pickle=False) as z:
            ref = z[f"reference_smooth_{n}"].copy()
        return (
            p.Fa,
            p.u0,
            P.T,
            ref,
            lambda y: y,
            "Same-grid DOP853 reference (Radau cross-check)",
        )

    u, T, f = E.setup_c("sod", n)
    rr = np.load(ROOT / "references/e6_ref_sod.npy", allow_pickle=False)
    m = E.N_REF // n
    assert E.N_REF % n == 0 and m % 2 == 0
    ref = 0.5 * (rr.reshape(n, m)[:, m // 2 - 1] + rr.reshape(n, m)[:, m // 2])

    return f, u, T, ref, lambda y: y[0], "fine-grid RK density"


def run(task):
    case, n, sigma, method, rep, outdir = task
    path = Path(outdir) / f"{case}_{n}_s{sigma:g}_{method}_r{rep}.json"
    if path.exists():
        return json.loads(path.read_text())

    base = method.split("_")[0]
    rec = dict(case=case, N=n, sigma=sigma, method=method, repeat=rep)

    try:
        f, u, T, ref, extract, kind = setup(case, n)
        owner = getattr(f, "__self__", None)
        minu = float(np.min(u))
        maxu = float(np.max(u))
        mass = float(np.mean(u))
        drift = 0.0
        accepted = 0
        minrho = float("inf")
        minp = float("inf")

        def mon(y):
            nonlocal minu, maxu, drift, accepted, minrho, minp
            accepted += 1
            if case == "pme":
                minu = min(minu, float(y.min()))
                maxu = max(maxu, float(y.max()))
                drift = max(drift, abs(float(y.mean()) - mass))
            if case == "sod":
                rho, _, p = E.prim(y)
                minrho = min(minrho, float(rho.min()))
                minp = min(minp, float(p.min()))

        c0 = time.process_time()
        w0 = time.perf_counter()
        if method == "rk":
            y, s = R.run_rk_c(f, u, T, sigma, monitor=mon)
        elif method == "hb":
            y, s = R.run_hb_c(f, u, T, sigma, B.TAB, monitor=mon)
        elif method == "lmm":
            # Instrument the LP calls, including the startup coefficient search.
            H = R.H
            original_feasible = H.feasible
            original_linprog = H.linprog
            lp_count = 0
            lp_cpu = 0.0

            def timed_feasible(*a, **kw):
                nonlocal lp_count, lp_cpu
                lp_count += 1
                tic = time.process_time()
                try:
                    return original_feasible(*a, **kw)
                finally:
                    lp_cpu += time.process_time() - tic

            def single_linprog(*a, **kw):
                kw["options"] = {
                    **kw.get("options", {}),
                    "threads": 1,
                    "parallel": False,
                }
                return original_linprog(*a, **kw)

            H.feasible = timed_feasible
            H.linprog = single_linprog

            try:
                y, s = R.run_lmm_c(f, u, T, sigma, sorted(B.TAB), monitor=mon)
            finally:
                H.feasible = original_feasible
                H.linprog = original_linprog

            s.update(coefficient_solves=lp_count, coefficient_cpu_s=lp_cpu)
        else:
            variant = method.partition("_")[2]
            growth = {"g101": 1.01, "g1035": 1.035}.get(variant, 1.02)

            y, s = poly.run(
                f,
                u,
                T,
                sigma,
                8 if base == "poly85" else 10,
                monitor=mon,
                policy="greedy" if variant == "greedy" else "smooth",
                growth=growth,
            )
        if method in ("rk", "hb"):
            s.update(coefficient_solves=0, coefficient_cpu_s=0.0)
        rec.update(cpu_s=time.process_time() - c0, wall_s=time.perf_counter() - w0)
        rec.update({k: v for k, v in s.items() if k != "after_step"})
        err = np.abs(extract(y) - ref)

        rec.update(
            error_L1=float(err.mean()),
            error_Linf=float(err.max()),
            reference=kind,
            ssp_check_scope=(
                "numerical LP feasibility"
                if base == "lmm"
                else (
                    "canonical stagewise FE guard"
                    if base in ("rk", "hb")
                    else "numerical polynomial weights and per-history FE guard"
                )
            ),
            FE_bound_scope=(
                "proved MOL bound" if case == "pme" else "operational WENO CFL bound"
            ),
            finite=bool(np.all(np.isfinite(y))),
            history_capacity={"rk": 1, "hb": 2, "lmm": 10, "poly85": 8, "poly105": 10}[
                base
            ],
            history_state_rhs_bytes_estimate=2
            * u.nbytes
            * {"rk": 1, "hb": 2, "lmm": 10, "poly85": 8, "poly105": 10}[base],
        )
        assert (
            rec["finite"]
            and abs(s["t_end"] - T) < 1e-12
            and accepted == s["accepted_steps"]
            and s["violations"] == 0
        )
        if case == "pme":
            rec.update(
                accepted_min=minu,
                accepted_max=maxu,
                mass_drift=drift,
                evaluated_min=owner.mn,
                evaluated_max=owner.mx,
                evaluated_mass_drift=owner.drift,
            )
            assert (
                min(minu, owner.mn) >= 0
                and max(maxu, owner.mx) <= float(u.max()) + 1e-10
                and max(drift, owner.drift) < 1e-10
            )
        if case == "sod":
            rec.update(min_rho=minrho, min_p=minp)
            assert minrho > 0 and minp > 0
        if method.startswith("poly"):
            assert s["poly_steps"] > 0, "no polynomial steps (RK-only)"
            assert (
                s["max_fe_utilization"] <= sigma
                and s["accepted_steps"] == s["poly_steps"] + s["rk_steps"]
            )
    except Exception as ex:
        rec["failure"] = repr(ex)
        rec["traceback"] = traceback.format_exc()

    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pilot", "full", "timing", "sensitivity"))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--output", default="B91_results")
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()
    assert args.jobs > 0 and args.repeats > 0
    if args.mode == "timing" and args.jobs != 1:
        ap.error("timing must be serial")
    out = (
        Path(args.output) if Path(args.output).is_absolute() else ROOT / args.output
    ) / args.mode
    out.mkdir(parents=True, exist_ok=True)

    names = [
        "b91/poly.py",
        "b91/run_b91.py",
        "code/cert_runners.py",
        "code/hbssp.py",
        "configs/table_k2_s78_p5_mix.json",
        "audit/ablation_B4.py",
        "audit/porous_medium_B5.py",
        "audit/B5_fields.npz",
        "references/e6_ref_sod.npy",
        "code/e6_workprec_lib.py",
        "code/rerun_cert_lib.py",
        "code/phase4.py",
        "code/pp_euler.py",
        "code/e7_positivity.py",
        "requirements.txt",
    ]

    env = dict(
        python=sys.version,
        numpy=np.__version__,
        scipy=scipy.__version__,
        platform=platform.platform(),
        cpu=platform.processor(),
        cpu_count=os.cpu_count(),
        jobs=args.jobs,
        threads=1,
        highs_threads=1,
        hashes={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in names},
    )
    if Path("/proc/cpuinfo").exists():
        env["cpu_model"] = next(
            (
                v.split(":", 1)[-1].strip()
                for v in Path("/proc/cpuinfo").read_text().splitlines()
                if v.startswith("model name")
            ),
            "unknown",
        )

    ep = out / "environment.json"
    if ep.exists() and json.loads(ep.read_text()) != env:
        raise RuntimeError("environment/code/jobs changed; use new --output directory")

    ep.write_text(json.dumps(env, indent=2) + "\n")
    cases = (
        [("smooth", 50), ("pme", 32), ("sod", 100)] if args.mode == "pilot" else CASES
    )
    if args.mode == "sensitivity":
        cases = [("smooth", 100), ("pme", 64), ("sod", 400)]
    methods = SENS_METHODS if args.mode == "sensitivity" else METHODS

    tasks = [
        (c, n, sg, m, r, str(out))
        for c, n in cases
        for sg in (
            (0.9,)
            if args.mode != "full"
            else ((0.9, 0.98) if c == "sod" else (0.125, 0.25, 0.5, 0.7, 0.9, 0.98))
        )
        for m in methods
        for r in range(1, (args.repeats if args.mode == "timing" else 1) + 1)
    ]
    plan = [
        dict(case=c, N=n, sigma=sg, method=m, repeat=r) for c, n, sg, m, r, _ in tasks
    ]
    pp = out / "plan.json"
    if pp.exists() and json.loads(pp.read_text()) != plan:
        raise RuntimeError("task plan changed; use new output directory")

    pp.write_text(json.dumps(plan, indent=2) + "\n")
    if args.retry_failed:
        for p in out.glob("*_r*.json"):
            if "failure" in json.loads(p.read_text()):
                p.unlink()

    results = []

    def report(rec):
        results.append(rec)
        print(
            rec["case"],
            rec["N"],
            rec["sigma"],
            rec["method"],
            rec["repeat"],
            "nf",
            rec.get("nf"),
            "err",
            rec.get("error_L1"),
            "poly",
            rec.get("poly_steps"),
            "failure",
            rec.get("failure"),
            flush=True,
        )

    if args.jobs == 1:
        for t in tasks:
            report(run(t))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for fut in as_completed([pool.submit(run, t) for t in tasks]):
                report(fut.result())

    cols = sorted(set().union(*(r.keys() for r in results)) - {"traceback", "q_hist"})
    results.sort(
        key=lambda r: (r["case"], r["N"], r["sigma"], r["method"], r["repeat"])
    )

    with (out / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    failures = sum("failure" in r for r in results)
    if args.mode == "timing":
        med = []
        for case, n in cases:
            for m in methods:
                rr = [
                    r
                    for r in results
                    if r["case"] == case
                    and r["N"] == n
                    and r["method"] == m
                    and "failure" not in r
                ]
                if len(rr) == args.repeats:
                    med.append(
                        dict(
                            case=case,
                            N=n,
                            method=m,
                            sigma=0.9,
                            repeats=len(rr),
                            cpu_median_s=statistics.median(r["cpu_s"] for r in rr),
                            wall_median_s=statistics.median(r["wall_s"] for r in rr),
                            coefficient_cpu_median_s=statistics.median(
                                r["coefficient_cpu_s"] for r in rr
                            ),
                            nf_min=min(r["nf"] for r in rr),
                            nf_max=max(r["nf"] for r in rr),
                            error_L1_min=min(r["error_L1"] for r in rr),
                            error_L1_max=max(r["error_L1"] for r in rr),
                        )
                    )

        if med:
            with (out / "timing_medians.csv").open("w") as f:
                w = csv.DictWriter(f, fieldnames=list(med[0]))
                w.writeheader()
                w.writerows(med)

    (out / "status.json").write_text(
        json.dumps(
            dict(
                expected=len(tasks),
                completed=len(results),
                failed=failures,
                mode=args.mode,
            ),
            indent=2,
        )
        + "\n"
    )
    print("TOTAL", len(results), "FAIL", failures, flush=True)
    sys.exit(int(failures > 0))


if __name__ == "__main__":
    main()
