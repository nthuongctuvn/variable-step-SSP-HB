"""Matched spatial operators and canonical HB methods.
Fixed uses a uniform mesh, Restart uses {1}, and VSS uses the full ratio table.
All RHS calls counted, including startup, cache, rejected trials. No tuning on errors.
"""

import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT / "code")
sys.path.insert(0, str(ROOT / "code"))

import phase4 as P
import cert_runners as R
import rerun_cert_lib as A
import e6_workprec_lib as E
import e7_positivity as X
import pp_euler as PP

TAB = P.load_table(78, "_mix")
C1 = TAB[1.0][2]
ONE = P.HBTable({1.0: TAB[1.0]})
ONE.canonical = {1.0: TAB.canonical[1.0]}


def tv(u):
    return float(np.sum(abs(u - np.roll(u, 1))))


def fixed(f, u, T, sigma, D, mon, trace):
    n = max(1, math.ceil(T / (sigma * C1 * D)))
    h = T / n
    while not R._within(h, C1, D):
        n += 1
        h = T / n

    st = R._stats(mon)
    check = R._check_for(f, None)
    yp = np.asarray(u, float)
    fp, dp = R._eval(f, yp, st, check)
    yc, actual, fc, dc = R.rk_step_c(
        f, yp, fp, dp, h, sigma, st, cap=h, admissible=check
    )
    if actual != h:
        raise RuntimeError("uniform startup reduced; fixed configuration failed")

    st["startup_steps"] = 1
    st["accepted_steps"] = 1
    mon(yc)
    trace.append(dict(kind="startup", h=h, t=h, q=None, input_D=dp, r=6.0))

    for i in range(1, n):
        d = min(dp, dc)
        yn, fn, dn = R.hb_trial(
            f, yp, yc, fp, fc, dp, dc, h, TAB.canonical[1.0], st, True, check
        )
        st["steps"] += 1
        st["accepted_steps"] += 1
        mon(yn)
        trace.append(dict(kind="hb", h=h, t=(i + 1) * h, q=1.0, input_D=d, r=C1))
        yp, yc, fp, fc, dp, dc = yc, yn, fc, fn, dc, dn

    st["t_end"] = n * h

    return yc, st


def smooth(n):
    f, u, avg, dx = A.advect(n)
    T = 2.0
    return (
        f,
        u,
        T,
        0.5 * dx / 1.75,
        avg(A.A(T)),
        lambda y: y[:-1],
        None,
        "analytic cell averages",
        None,
    )


def burgers():
    n = 200
    dx = 1 / n
    x = (np.arange(n) + 0.5) * dx
    u = np.sin(2 * np.pi * x)

    def f(v):
        up, um = np.maximum(v, 0), np.minimum(v, 0)
        fl = 0.5 * up**2 + 0.5 * np.roll(um, -1) ** 2
        return -(fl - np.roll(fl, 1)) / dx, dx / np.max(abs(v))

    return (
        f,
        u,
        1.0,
        dx / max(abs(u)),
        None,
        lambda y: y,
        tv,
        "same-grid RK sigma=.0125",
        None,
    )


def jump(up):
    n = 200
    dx = 1 / n
    x = (np.arange(n) + 0.5) * dx
    u = ((x > 0.25) & (x < 0.6)).astype(float)

    def f(Y):
        a = (2.0 if Y[-1] < 1 else 0.25) if up else (0.25 if Y[-1] < 1 else 2.0)
        v = Y[:-1]
        return np.append(-a * (v - np.roll(v, 1)) / dx, 1.0), dx / a

    integral = 2.0 + 0.25 * 2 if up else 0.25 + 2.0 * 2
    k = 2 * np.pi * np.fft.fftfreq(n)
    ref = np.fft.ifft(
        np.fft.fft(u) * np.exp(-integral * (1 - np.exp(-1j * k)) / dx)
    ).real

    return (
        f,
        np.append(u, 0.0),
        3.0,
        dx / 2.0,
        ref,
        lambda y: y[:-1],
        lambda y: tv(y[:-1]),
        "exact semidiscrete (FFT)",
        None,
    )


def euler(name):
    u, T, f = E.setup_c(name, 400)
    rr = np.load(ROOT / "references" / f"e6_ref_{name}.npy")
    m = E.N_REF // 400
    ref = 0.5 * (rr.reshape(400, m)[:, m // 2 - 1] + rr.reshape(400, m)[:, m // 2])
    return f, u, T, None, ref, lambda y: y[0], None, "fine-grid RK density", name


def pp(name, n):
    u, T, xl, xr, bc = X.init(name, n)
    S = PP.Solver(n, xl, xr, bc=bc)
    return (
        S.Fa,
        u,
        T,
        None,
        None,
        lambda y: y[0],
        None,
        "no error reference (histogram only)",
        None,
    )


CASES = [
    ("burgers200", burgers, (0.9, 1.0), True),
    ("smooth50", lambda: smooth(50), (0.9,), True),
    ("smooth100", lambda: smooth(100), (0.9,), True),
    ("smooth200", lambda: smooth(200), (0.9,), True),
    ("jump_up200", lambda: jump(True), (0.9, 1.0), True),
    ("jump_down200", lambda: jump(False), (0.9, 1.0), True),
    ("sod400", lambda: euler("sod"), (0.9,), True),
    ("shu400", lambda: euler("shu_osher"), (0.9,), True),
    ("r123_200", lambda: pp("r123", 200), (0.9,), False),
    ("leblanc800", lambda: pp("leblanc", 800), (0.9,), False),
    ("sedov201", lambda: pp("sedov", 201), (0.9,), False),
]


def reference(maker):
    f, u, T, D, ref, extract, TV, refkind, eul = maker()
    meta = {}
    if eul:
        limits = []

        def ff(y):
            rhs, d = f(y)
            limits.append(d)
            return rhs, d

        ff.admissible = f.admissible
        y, st = R.run_rk_c(ff, u, T, 0.05)
        D = min(limits)
        meta.update(pilot_nf=st["nf"], pilot_Dmin=D, pilot_Dmax=max(limits))
    if ref is None and TV is not None:
        y1, s1 = R.run_rk_c(f, u, T, 0.025)
        y2, s2 = R.run_rk_c(f, u, T, 0.0125)
        ref = extract(y2)
        meta.update(
            reference_nf=s2["nf"],
            reference_check_nf=s1["nf"],
            reference_delta_L1=float(np.mean(abs(extract(y1) - ref))),
        )

    return D, ref, meta


def run(maker, method, sigma, D, ref):
    f, u, T, _, _, extract, TV, refkind, eul = maker()
    trace = []
    owner = getattr(f, "__self__", None)
    tv0 = TV(u) if TV else None
    tvmax = tv0
    tvviol = 0
    prev = tv0
    tvinc = 0

    def mon(y):
        nonlocal tvmax, tvviol, prev, tvinc
        if TV:
            v = TV(y)
            tvmax = max(tvmax, v)
            tvviol += int(v > tv0 * (1 + 1e-10))
            tvinc += int(v > prev * (1 + 1e-10))
            prev = v

    start = time.process_time()
    if method == "fixed":
        y, st = fixed(f, u, T, sigma, D, mon, trace)
    else:
        y, st = R.run_hb_c(
            f,
            u,
            T,
            sigma,
            ONE if method == "reactive" or method.startswith("restart") else TAB,
            monitor=mon,
            trace=trace,
            restart_growth=(
                1.0625
                if method == "restart"
                else (
                    float(method.split("_")[1])
                    if method.startswith("restart_")
                    else None
                )
            ),
        )

    rec = {k: v for k, v in st.items() if k != "after_step"}
    rec["cpu_s"] = time.process_time() - start
    hb = [a for a in trace if a["kind"] == "hb"]
    hist = {str(q): sum(a["q"] == q for a in hb) for q in TAB}
    rec["q_hist"] = hist
    util = [a["h"] / (a["r"] * a["input_D"]) for a in hb]
    nonunit = sum(v for k, v in hist.items() if k != "1.0")

    rec.update(
        hmin=min(a["h"] for a in trace),
        hmax=max(a["h"] for a in trace),
        nonunit_steps=nonunit,
        nonunit_fraction=nonunit / len(hb) if hb else None,
        mean_input_FE_utilization=float(np.mean(util)) if util else None,
        max_input_FE_utilization=max(util) if util else None,
        err_L1=float(np.mean(abs(extract(y) - ref))) if ref is not None else None,
        refkind=refkind,
        tv0=tv0,
        tvmax=tvmax,
        tv_violations=tvviol if TV else None,
        tv_step_increases=tvinc if TV else None,
        finite=bool(np.all(np.isfinite(y))),
        trace=trace,
    )
    if isinstance(owner, PP.Solver):
        rec.update(min_rho=owner.stats["min_rho"], min_p=owner.stats["min_p"])
    if refkind in ("analytic cell averages", "exact semidiscrete (FFT)"):
        rec["augmented_clock_error"] = float(abs(y[-1] - T))
    assert (
        abs(st["t_end"] - T) <= 1e-13 * max(1, T)
        and rec["finite"]
        and st["violations"] == 0
    )
    assert (
        sum(hist.values()) == st["steps"]
        and len(trace) == st["accepted_steps"] == st["steps"] + st["rk_steps"]
    )
    assert st["rk_steps"] == st["startup_steps"] + st["terminal_steps"] + st["restarts"]

    return rec


def main():
    out = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "table_sha256": hashlib.sha256(
            (ROOT / "configs/table_k2_s78_p5_mix.json").read_bytes()
        ).hexdigest(),
        "cases": {},
    }
    path = ROOT / "audit/ablation_B4.json"
    if path.exists():
        out = json.loads(path.read_text())
        assert (
            out["table_sha256"]
            == hashlib.sha256(
                (ROOT / "configs/table_k2_s78_p5_mix.json").read_bytes()
            ).hexdigest()
        )

    for name, maker, sigmas, allmethods in CASES:
        if len(sys.argv) > 1 and name not in sys.argv[1:]:
            continue

        D, ref, meta = reference(maker)

        for sigma in sigmas:
            key = f"{name}_s{sigma}"
            case = {
                "case": name,
                "sigma": sigma,
                "fixed_D": D,
                "reference_meta": meta,
                "methods": {},
            }

            for method in (
                ("fixed", "reactive", "restart", "vss") if allmethods else ("vss",)
            ):
                try:
                    r = run(maker, method, sigma, D, ref)
                    case["methods"][method] = r

                    print(
                        key,
                        method,
                        "nf",
                        r["nf"],
                        "hb",
                        r["steps"],
                        "rk",
                        r["rk_steps"],
                        "restart",
                        r["restarts"],
                        "term",
                        r["terminal_steps"],
                        "reject",
                        r["rejected"],
                        "qne1",
                        r["nonunit_steps"],
                        "err",
                        r["err_L1"],
                        "TVmax",
                        r["tvmax"],
                        flush=True,
                    )
                except Exception as ex:
                    case["methods"][method] = {"error": repr(ex)}
                    print(key, method, "ERROR", repr(ex), flush=True)

            out["cases"][key] = case
            path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")

    cols = [
        "case",
        "sigma",
        "method",
        "nf",
        "steps",
        "rk_steps",
        "startup_steps",
        "restarts",
        "terminal_steps",
        "rejected",
        "nonunit_steps",
        "nonunit_fraction",
        "mean_input_FE_utilization",
        "err_L1",
        "tvmax",
        "tv_violations",
        "min_rho",
        "min_p",
        "cpu_s",
        "hmin",
        "hmax",
        "error",
    ]

    with (ROOT / "audit/ablation_B4.csv").open("w") as file:
        w = csv.DictWriter(file, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for c in out["cases"].values():
            for method, r in c["methods"].items():
                w.writerow(dict(case=c["case"], sigma=c["sigma"], method=method, **r))


if __name__ == "__main__":
    main()
    result = json.loads((ROOT / "audit/ablation_B4.json").read_text())
    assert all(
        "error" not in r
        for c in result["cases"].values()
        for r in c["methods"].values()
    )
