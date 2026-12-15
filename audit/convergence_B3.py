"""Convergence on prescribed meshes using canonical coefficients."""

import csv
import hashlib
import json
import math
import os
import platform
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy.special import ellipj, ellipk
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT / "code")
sys.path.insert(0, str(ROOT / "code"))

import phase4 as P
import cert_runners as R

TEND = 5.0
NS = [16, 32, 64, 128, 256, 512, 1024]
TABLES = {"HB7": (7, "_fine_pol"), "HB8": (8, "_fine_pol"), "Mixed": (78, "_mix")}


def mesh(n, kind, qs):
    weights = [1.0]
    ratios = []
    targets = [q for q in qs if q != 1.0]
    j = 0

    while len(weights) < n:
        if kind == "uniform":
            q = 1.0
        elif kind == "alternating":
            q = 2.0 if len(weights) % 2 else 0.5
        elif kind == "all_ratios":
            # Bounded deterministic walk; compensation ratios .5 and 2.
            if weights[-1] < 1.0:
                q = 2.0
            elif weights[-1] >= 2.0:
                q = 0.5
            else:
                q = targets[j % len(targets)]
                j += 1
        else:
            raise ValueError(kind)

        ratios.append(q)
        weights.append(weights[-1] * q)

    h = np.asarray(weights) * (TEND / math.fsum(weights))
    assert np.allclose(h[1:] / h[:-1], ratios, rtol=5e-15, atol=0)
    assert abs(math.fsum(h) - TEND) < 5e-14
    assert max(h) / min(h) <= 8.000000000001
    t = np.r_[0.0, np.cumsum(h)]
    t[-1] = math.fsum(h)

    return h, t, ratios


# Analytic pendulum solution (theta0=1), in Jacobi elliptic functions.
k = np.sin(0.5)
m = k * k
K = ellipk(m)


def pend_ref(t):
    sn, cn, _, _ = ellipj(K - np.asarray(t), m)
    return np.stack([2 * np.arcsin(k * sn), -2 * k * cn], axis=-1)


def pend_f(y):
    return np.array([y[1], -np.sin(y[0])]), np.inf


# No SSP assertion for pendulum: infinity is a placeholder, certify=False.
def decay_ref(t):
    return (1 / (1 + np.asarray(t)))[..., None]


def decay_f(y):
    return -y * y, 1 / float(y[0])


def positive(y):
    return bool(np.all(y > 0))


PROBLEMS = {
    "pendulum": (np.array([1.0, 0.0]), pend_f, pend_ref, False, None),
    "quadratic_decay": (np.array([1.0]), decay_f, decay_ref, True, positive),
}


def run(tab, problem, kind, n, startup):
    y0, fa, ref, cert, check = PROBLEMS[problem]
    h, t, ratios = mesh(n, kind, sorted(tab))
    exact = ref(t)
    st = R._stats(None)
    yp = y0.copy()
    fp, dp = R._eval(fa, yp, st, check)
    if startup == "exact":
        yc = exact[1].copy()
        fc, dc = R._eval(fa, yc, st, check)
    else:
        yc, actual, fc, dc = R.rk_step_c(
            fa, yp, fp, dp, h[0], 1.0, st, cap=h[0], certify=cert, admissible=check
        )
        assert actual == h[0], (actual, h[0])

    err0 = float(np.max(np.abs(yc - exact[1])))
    emax = err0
    min_output = float(min(yp.min(), yc.min()))

    for i, q in enumerate(ratios, 1):
        yn, fn, dn = R.hb_trial(
            fa, yp, yc, fp, fc, dp, dc, h[i], tab.canonical[q], st, cert, check
        )
        emax = max(emax, float(np.max(np.abs(yn - exact[i + 1]))))
        min_output = min(min_output, float(yn.min()))
        yp, yc, fp, fc, dp, dc = yc, yn, fc, fn, dc, dn

    hist = Counter(ratios)

    return dict(
        N=n,
        hmax=float(max(h)),
        hmin=float(min(h)),
        mesh_ratio=float(max(h) / min(h)),
        nonunit_fraction=1 - hist[1.0] / (n - 1),
        distinct_q=len(hist),
        q_hist={str(q): hist[q] for q in sorted(tab)},
        t_end=float(t[-1]),
        startup_error=err0,
        endpoint_error=float(np.max(np.abs(yc - exact[-1]))),
        max_error=emax,
        nf=st["nf"],
        min_output=min_output,
        ssp_checks_enforced=cert,
        violations=st["violations"],
        rate_max=None,
        rate_endpoint=None,
    )


def main():
    tt = np.linspace(0, TEND, 101)
    rr = solve_ivp(
        lambda t, y: pend_f(y)[0],
        (0, TEND),
        PROBLEMS["pendulum"][0],
        t_eval=tt,
        rtol=3e-14,
        atol=1e-16,
        method="DOP853",
    )
    discrepancy = float(np.max(np.abs(rr.y.T - pend_ref(tt))))
    assert rr.success and discrepancy < 1e-12

    out = {
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "pendulum_reference_dop853_max_difference": discrepancy,
        "table_sha256": {},
        "cases": [],
    }

    for name, (s, suffix) in TABLES.items():
        tab = P.load_table(s, suffix)
        assert len(tab.canonical) == 12
        filename = f"table_k2_s{s}_p5{suffix}.json"
        out["table_sha256"][filename] = hashlib.sha256(
            (ROOT / "configs" / filename).read_bytes()
        ).hexdigest()

        for prob in PROBLEMS:
            for kind in ("uniform", "alternating", "all_ratios"):
                if kind == "uniform" and name != "Mixed":
                    continue

                for startup in (
                    ("exact", "rk4")
                    if name == "Mixed" and kind != "uniform"
                    else ("exact",)
                ):
                    rows = []
                    for n in NS:
                        a = run(tab, prob, kind, n, startup)
                        if rows:
                            prev = rows[-1]
                            den = math.log(prev["hmax"] / a["hmax"])
                            assert den > 0
                            for e in ("max", "endpoint"):
                                if a[e + "_error"] > 0 and prev[e + "_error"] > 0:
                                    a["rate_" + e] = (
                                        math.log(prev[e + "_error"] / a[e + "_error"])
                                        / den
                                    )

                        rows.append(a)

                    window = [a for a in rows if 32 <= a["N"] <= 256]

                    fit = float(
                        np.polyfit(
                            np.log([a["hmax"] for a in window]),
                            np.log([a["max_error"] for a in window]),
                            1,
                        )[0]
                    )

                    out["cases"].append(
                        dict(
                            method=name,
                            problem=prob,
                            mesh=kind,
                            startup=startup,
                            fit_max_N32_256=fit,
                            rows=rows,
                        )
                    )

                    print(
                        name,
                        prob,
                        kind,
                        startup,
                        "fit",
                        round(fit, 4),
                        "error256",
                        rows[4]["max_error"],
                        "rates",
                        [round(a["rate_max"], 3) for a in rows[1:]],
                        flush=True,
                    )

    dest = ROOT / "audit"
    (dest / "convergence_B3.json").write_text(json.dumps(out, indent=2) + "\n")

    with (dest / "convergence_B3.csv").open("w", newline="") as f:
        fields = ["method", "problem", "mesh", "startup", "fit_max_N32_256"] + list(
            out["cases"][0]["rows"][0]
        )
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()

        for c in out["cases"]:
            for a in c["rows"]:
                w.writerow(
                    {
                        **{k: v for k, v in c.items() if k != "rows"},
                        **a,
                        "q_hist": json.dumps(a["q_hist"]),
                    }
                )


if __name__ == "__main__":
    main()
