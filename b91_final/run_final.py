"""Temporal-error analysis and matched-threshold timing."""

import os

for k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[k] = "1"

import argparse
import csv
import hashlib
import json
import platform
import random
import statistics
import sys
import tempfile
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "b91_final"
sys.path.insert(0, str(ROOT / "b91"))

import run_b91 as B

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix

OLD = {}


def load_full():
    global OLD
    records = [
        json.loads(p.read_text())
        for p in sorted((ROOT / "B91_results/full").glob("*_r1.json"))
    ]
    assert len(records) == 230 and all(
        "failure" not in r for r in records
    ), "Run the full polynomial comparison first"
    OLD = {(r["case"], r["N"], r["sigma"], r["method"]): r for r in records}
    assert len(OLD) == 230


TARGETS = (1e-8, 1e-10, 1e-11)
SIGMAS = (0.125, 0.25, 0.5, 0.7, 0.9, 0.98)


def dump(p, x):
    p = Path(p)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")
    t.replace(p)


def csvout(p, rows):
    if not rows:
        return
    cols = sorted(set().union(*(r.keys() for r in rows)) - {"traceback", "q_hist"})
    with Path(p).open("w") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def select():
    rows = []
    for target in TARGETS:
        for m in B.METHODS:
            rr = [
                r
                for (c, n, s, mm), r in OLD.items()
                if c == "pme" and n == 64 and mm == m and r["error_L1"] <= target
            ]
            if not rr:
                rows.append(dict(target=target, method=m, eligible=False))
                continue

            r = min(rr, key=lambda r: (r["nf"], r["error_L1"], r["sigma"]))

            rows.append(
                dict(
                    target=target,
                    method=m,
                    eligible=True,
                    sigma=r["sigma"],
                    full_sweep_nf=r["nf"],
                    full_sweep_error_L1=r["error_L1"],
                )
            )

    return rows


def ref(n, out):
    path = out / f"reference_{n}.npz"
    meta = out / f"reference_{n}.json"
    if path.exists() and meta.exists():
        return json.loads(meta.read_text())

    f, u, T, exact, extract, kind = B.setup("smooth", n)
    u0 = u[:-1].copy()

    def rhs(t, v):
        return f(np.append(v, t))[0][:-1]

    def rhs_tau(t, v):
        return rhs(0.0, v)

    tau = float(B.B.A.A(T))
    sparsity = lil_matrix((n, n), dtype=bool)
    for i in range(n):
        for j in range(-3, 3):
            sparsity[i, (i + j) % n] = True

    d0 = solve_ivp(
        rhs, (0, T), u0, method="DOP853", rtol=2.3e-14, atol=2e-15, max_step=1 / n
    )
    d = solve_ivp(
        rhs, (0, T), u0, method="DOP853", rtol=2.3e-14, atol=2e-15, max_step=0.5 / n
    )

    r = solve_ivp(
        rhs_tau,
        (0, tau),
        u0,
        method="Radau",
        rtol=3e-13,
        atol=3e-15,
        jac_sparsity=sparsity.tocsr(),
    )
    assert d0.success and d.success and r.success and d.t[-1] == T and r.t[-1] == tau
    v = d.y[:, -1]
    w = r.y[:, -1]
    assert np.isfinite(v).all() and np.isfinite(w).all()
    l1 = lambda x: float(np.mean(np.abs(x)))
    delta = l1(v - w)
    refinement = l1(v - d0.y[:, -1])
    floor = 10 * max(
        delta, refinement, np.finfo(float).eps * max(1.0, float(np.max(np.abs(v))))
    )

    result = dict(
        N=n,
        T=T,
        tau=tau,
        reference="DOP853 original time",
        crosscheck="Radau transport time",
        dop853_rtol=2.3e-14,
        dop853_atol=2e-15,
        radau_rtol=3e-13,
        radau_atol=3e-15,
        dop853_max_step=0.5 / n,
        dop853_coarse_max_step=1 / n,
        dop853_nfev=d.nfev,
        dop853_coarse_nfev=d0.nfev,
        dop853_refinement_L1=refinement,
        radau_nfev=r.nfev,
        reference_delta_L1=delta,
        reference_delta_Linf=float(np.max(np.abs(v - w))),
        heuristic_L1_resolution=floor,
        space_error_L1=l1(v - exact),
        space_error_Linf=float(np.max(np.abs(v - exact))),
    )
    assert (
        max(delta, refinement) < 1e-13
    ), f"Reference disagreement at N={n}: {delta}, refinement={refinement}"
    np.savez_compressed(
        path, mol=v, radau=w, dop853_coarse=d0.y[:, -1], exact=exact, initial=u0
    )
    dump(meta, result)
    print("REFERENCE", n, "delta", delta, "space", result["space_error_L1"], flush=True)

    return result


def task_run(task):
    if not OLD:
        load_full()
    c, n, sg, m, rep, outname, refname = task
    out = Path(outname)
    p = out / f"{c}_{n}_s{sg:g}_{m}_r{rep}.json"
    if p.exists():
        return json.loads(p.read_text())

    rec = dict(case=c, N=n, sigma=sg, method=m, repeat=rep)
    original = B.setup
    captured = {}

    try:
        if c == "smooth":

            def capture_setup(case, N):
                f, u, T, r, extract, kind = original(case, N)

                def capture(y):
                    captured["state"] = np.array(y, copy=True)
                    return extract(y)

                return f, u, T, r, capture, kind

            B.setup = capture_setup

        with tempfile.TemporaryDirectory(dir=out) as d:
            rec = B.run((c, n, sg, m, rep, d))
        if "failure" in rec:
            raise RuntimeError(rec["failure"])

        old = OLD[c, n, sg, m]
        rec.update(
            full_sweep_nf=old["nf"],
            full_sweep_error_L1=old["error_L1"],
            nf_matches_full_sweep=rec["nf"] == old["nf"],
            error_delta_from_full_sweep=abs(rec["error_L1"] - old["error_L1"]),
        )
        rec["full_sweep_regression_pass"] = rec["nf_matches_full_sweep"] and rec[
            "error_delta_from_full_sweep"
        ] <= max(2e-13, 1e-5 * old["error_L1"])
        if c == "smooth":
            state = captured["state"]
            v = state[:-1]
            rp = Path(refname)
            meta = json.loads((rp / f"reference_{n}.json").read_text())

            with np.load(rp / f"reference_{n}.npz", allow_pickle=False) as z:
                mol = z["mol"]
                exact = z["exact"]
                radau = z["radau"]

            et = v - mol
            es = mol - exact
            ea = v - exact
            l1 = lambda x: float(np.mean(np.abs(x)))
            t = l1(et)
            s = l1(es)
            a = l1(ea)
            assert abs(a - rec["error_L1"]) < 1e-14

            rec.update(
                error_time_L1=t,
                error_time_Linf=float(np.max(abs(et))),
                error_time_Radau_L1=l1(v - radau),
                error_space_L1=s,
                error_total_L1=a,
                reference_delta_L1=meta["reference_delta_L1"],
                heuristic_L1_resolution=meta["heuristic_L1_resolution"],
                time_error_resolved=t > meta["heuristic_L1_resolution"],
                cancellation_index=1 - a / (t + s) if t + s > 0 else None,
                time_clock_error=abs(float(state[-1]) - meta["T"]),
            )
            np.save(out / (p.stem + "_state.npy"), state, allow_pickle=False)
    except Exception as exc:
        rec.update(failure=repr(exc), traceback=traceback.format_exc())
    finally:
        B.setup = original

    dump(p, rec)

    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pilot", "advection", "timing"))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--output", default="B91_final_results")
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()
    assert a.jobs >= 1
    if a.mode == "timing" and a.jobs != 1:
        ap.error("timing must be serial")
    load_full()
    manifest = {
        str(p.relative_to(ROOT)): sha(p)
        for p in sorted((ROOT / "configs").glob("table_k2_*.json"))
    }
    print("PASS: freshly generated full-sweep inputs", flush=True)
    out = (ROOT / a.output).resolve() / a.mode
    out.mkdir(parents=True, exist_ok=True)
    cpu = "unknown"
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            cpu,
        )

    e = dict(
        python=sys.version,
        numpy=np.__version__,
        scipy=scipy.__version__,
        platform=platform.platform(),
        cpu_model=cpu,
        cpu_count=os.cpu_count(),
        jobs=a.jobs,
        threads=1,
        highs_threads=1,
        hashes=manifest,
    )
    ep = out / "environment.json"
    if ep.exists() and json.loads(ep.read_text()) != e:
        raise RuntimeError("Environment/code/jobs changed; use new --output directory")

    dump(ep, e)
    selection = select()
    dump(out / "selection.json", selection)
    csvout(out / "selection.csv", selection)
    pairs = sorted({(r["method"], r["sigma"]) for r in selection if r["eligible"]})
    refs = out / "references"
    refs.mkdir(exist_ok=True)
    if a.mode in ("pilot", "advection"):
        for n in (100, 400):
            ref(n, refs)
    if a.mode == "advection":
        plan = [
            ("smooth", n, s, m, 1)
            for n in (100, 400)
            for s in SIGMAS
            for m in B.METHODS
        ]
    elif a.mode == "pilot":
        plan = (
            [("smooth", 100, 0.9, m, 1) for m in B.METHODS]
            + [("smooth", 400, 0.9, m, 1) for m in ("rk", "hb", "poly105")]
            + [("pme", 64, 0.98, "hb", 1), ("pme", 64, 0.98, "poly105", 1)]
        )
    else:
        plan = []
        for rep in (1, 2, 3):
            block = [("pme", 64, s, m, rep) for m, s in pairs]
            random.Random(9100 + rep).shuffle(block)
            plan.extend(block)

    pp = out / "plan.json"
    pl = [dict(case=c, N=n, sigma=s, method=m, repeat=r) for c, n, s, m, r in plan]
    if pp.exists() and json.loads(pp.read_text()) != pl:
        raise RuntimeError("Plan changed")

    dump(pp, pl)
    if a.retry_failed:
        for p in out.glob("*_r*.json"):
            if "failure" in json.loads(p.read_text()):
                p.unlink()

    tasks = [(*t, str(out), str(refs)) for t in plan]
    rows = []

    def report(r):
        rows.append(r)
        print(
            r["case"],
            r["N"],
            r["sigma"],
            r["method"],
            r["repeat"],
            "nf",
            r.get("nf"),
            "time_error",
            r.get("error_time_L1"),
            "cpu",
            r.get("cpu_s"),
            "full_sweep_match",
            r.get("full_sweep_regression_pass"),
            "failure",
            r.get("failure"),
            flush=True,
        )

    if a.jobs == 1:
        for t in tasks:
            report(task_run(t))
    else:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            for fut in as_completed([pool.submit(task_run, t) for t in tasks]):
                report(fut.result())

    rows.sort(key=lambda r: (r["case"], r["N"], r["method"], r["sigma"], r["repeat"]))
    csvout(out / "summary.csv", rows)
    if a.mode == "timing":
        med = []
        for m, s in pairs:
            rr = [
                r
                for r in rows
                if r["method"] == m and r["sigma"] == s and "failure" not in r
            ]
            if len(rr) == 3:
                med.append(
                    dict(
                        method=m,
                        sigma=s,
                        repeats=3,
                        nf_min=min(r["nf"] for r in rr),
                        nf_max=max(r["nf"] for r in rr),
                        cpu_median_s=statistics.median(r["cpu_s"] for r in rr),
                        cpu_min_s=min(r["cpu_s"] for r in rr),
                        cpu_max_s=max(r["cpu_s"] for r in rr),
                        wall_median_s=statistics.median(r["wall_s"] for r in rr),
                        coefficient_cpu_median_s=statistics.median(
                            r["coefficient_cpu_s"] for r in rr
                        ),
                        error_L1_max=max(r["error_L1"] for r in rr),
                        full_sweep_regression_pass=all(
                            r["full_sweep_regression_pass"] for r in rr
                        ),
                    )
                )

        csvout(out / "timing_medians.csv", med)
        matched = []

        for r in selection:
            matches = [
                v
                for v in med
                if r["eligible"]
                and v["method"] == r["method"]
                and v["sigma"] == r["sigma"]
            ]
            matched.append(
                {
                    **r,
                    **(matches[0] if matches else {}),
                    "threshold_verified": bool(
                        matches and matches[0]["error_L1_max"] <= r["target"]
                    ),
                }
            )

        csvout(out / "matched_thresholds.csv", matched)

    failures = sum("failure" in r for r in rows)
    mismatches = sum(
        not r.get("full_sweep_regression_pass", False)
        for r in rows
        if "failure" not in r
    )

    dump(
        out / "status.json",
        dict(
            mode=a.mode,
            expected=len(tasks),
            completed=len(rows),
            failed=failures,
            full_sweep_regression_mismatches=mismatches,
        ),
    )

    print(
        "TOTAL",
        len(rows),
        "FAIL",
        failures,
        "FULL-SWEEP MISMATCH",
        mismatches,
        flush=True,
    )
    sys.exit(int(failures > 0 or mismatches > 0))


if __name__ == "__main__":
    main()
