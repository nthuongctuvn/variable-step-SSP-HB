"""Independent algebraic/temporal verification of both polynomial extensions."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from poly import *

import sympy as sp

import cert_runners as R
import hbssp as H


def independent(k, h, past):
    ids, tau = SPECS[k]
    tau = sp.Rational(tau.numerator, tau.denominator)
    h = sp.Rational(str(h))
    past = [sp.Rational(str(v)) / h for v in past]
    x = [sp.S.Zero]
    for v in past:
        x.append(x[-1] - v)
    M = [
        [x[i] ** j if j else 1 for i in ids]
        + [j * x[i] ** (j - 1) if j else 0 for i in ids]
        for j in range(6)
    ]

    for j, i in enumerate(ids[1:3], 1):
        row = [0] * 8
        row[j] = -tau * past[i - 1]
        row[4 + j] = 1
        M.append(row)

    w = sp.Matrix(M).inv() * sp.Matrix([1] * 6 + [0, 0])

    return list(w[:4]), list(w[4:])


def convergence(k, variable):
    errors = []
    for n in (32, 64, 128, 256):
        h = np.resize(np.array([1.0, 1.002] if variable else [1.0]), n)
        h /= h.sum()
        t = np.r_[0, np.cumsum(h)]
        ys = [np.array([1 / (1 + t[i])]) for i in range(k)]
        ids, _ = SPECS[k]

        for j in range(k, n + 1):
            a, b, c = coefficients(k, h[j - 1], h[j - k : j - 1][::-1])
            assert c > 0
            ys.append(
                sum(
                    aa * ys[-1 - i] - h[j - 1] * bb * ys[-1 - i] ** 2
                    for i, aa, bb in zip(ids, a, b)
                )
            )
            ys = ys[-k:]

        errors.append(abs(ys[-1][0] - 0.5))

    slopes = np.log2(np.array(errors[:-1]) / errors[1:])
    print(k, "variable" if variable else "uniform", "errors", errors, "slopes", slopes)
    assert slopes[-1] > 4.5


for k in SPECS:
    tests = [
        (q, [1] * (k - 1))
        for q in (
            Fraction(1, 2),
            Fraction(9, 10),
            Fraction(1),
            Fraction(101, 100),
            Fraction(11, 10),
            Fraction(2),
        )
    ]
    tests += [
        (1, [q ** (-i) for i in range(1, k)])
        for q in (
            Fraction(97, 100),
            Fraction(99, 100),
            Fraction(101, 100),
            Fraction(103, 100),
        )
    ]

    for h, past in tests:
        a, b, c = coefficients(k, h, past, True)
        ax, bx = independent(k, h, past)
        assert a == ax and b == bx
        aa, bb, cc = coefficients(k, float(h), list(map(float, past)))
        assert np.max(abs(np.array(a, float) - aa)) < 1e-10
        assert np.max(abs(np.array(b, float) - bb)) < 1e-10

    print(
        "exact interpolation vs independent moment system; float cross-check",
        k,
        len(tests),
        "PASS",
    )
    a, b, c = coefficients(k, 1, [1] * (k - 1), True)

    print(
        "C uniform",
        k,
        float(c),
        "alpha",
        list(map(float, a)),
        "beta",
        list(map(float, b)),
    )
    convergence(k, False)
    convergence(k, True)
    f = lambda y: (-y * y, 0.05 / float(y.max()))

    for pol, growth in [
        ("smooth", 1.02),
        ("smooth", 1.01),
        ("smooth", 1.035),
        ("greedy", 1.25),
    ]:
        y, s = run(f, np.array([1.0]), 1.0, 0.9, k, policy=pol, growth=growth)
        assert (
            s["poly_steps"] > 0
            and s["t_end"] == 1
            and y[0] > 0
            and s["max_fe_utilization"] <= 0.9
            and s["accepted_steps"] == s["poly_steps"] + s["rk_steps"]
        )

        print(
            k,
            pol,
            growth,
            "nf",
            s["nf"],
            "poly",
            s["poly_steps"],
            "resets",
            s["history_resets"],
            "FE max",
            s["max_fe_utilization"],
            "PASS",
        )

    # Tiny interval: guarded RK only, no history access before startup complete.
    y, s = run(f, np.array([1.0]), 1e-5, 0.9, k)
    assert s["poly_steps"] == 0 and s["t_end"] == 1e-5 and s["rk_steps"] == 1

# Compare 10-step seed against fixed-step LP comparator.
c, x = H.ssp_coefficient(H.lmm_stage(), 10, 5, r_hi=1.0)
v = H.unpack(x, 10, 1)
a, b, cp = coefficients(10, 1, [1] * 9)
ids, _ = SPECS[10]
assert (
    abs(c - cp) < 1e-6
    and np.max(abs(np.r_[v["d0"], v["d"]][list(ids)] - a)) < 1e-5
    and np.max(abs(np.r_[v["b"], v["e"]][list(ids)] - b)) < 1e-5
)
print("POLY105 fixed-step seed LP", c, "polynomial", cp, "PASS")
print("PASS ALL")
