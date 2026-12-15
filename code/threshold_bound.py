"""Upper bound on the SSP coefficient of variable-step k=2, s-stage, order-p
HB/MSRK methods: the optimal linear threshold factor R(q).

For y' = lambda*y, z = h_n*lambda, any such method gives
    y_{n+1} = psi_0(z) y_n + psi_1(z) y_{n-1},   deg psi_l <= s.
Linear order p:  psi_0(z) + psi_1(z) exp(-tau z) = exp(z) + O(z^{p+1}),  tau = 1/q.
Threshold factor r: psi_l(z) = sum_j g_lj (1 + z/r)^j with g_lj >= 0.
Since C(nonlinear) <= R(linear threshold),  C_opt(q) <= R_opt(q).
For fixed r the conditions are linear in g -> LP; bisection on r.
"""

import json
import glob
from math import comb, factorial

import numpy as np
from scipy.optimize import linprog


def feasible(s, p, q, r):
    tau = 1.0 / q
    n = 2 * (s + 1)
    A = np.zeros((p + 1, n))

    for m in range(p + 1):
        for j in range(s + 1):
            # psi_0 contribution: coefficient of z^m in (1+z/r)^j
            A[m, j] = comb(j, m) / r**m if m <= j else 0.0

            # psi_1 * exp(-tau z): sum_a [ (1+z/r)^j ]_a * (-tau)^(m-a)/(m-a)!
            A[m, s + 1 + j] = sum(
                comb(j, a) / r**a * (-tau) ** (m - a) / factorial(m - a)
                for a in range(0, min(j, m) + 1)
            )

    b = np.array([1.0 / factorial(m) for m in range(p + 1)])
    res = linprog(np.zeros(n), A_eq=A, b_eq=b, bounds=[(0, None)] * n, method="highs")

    return res.status == 0


def R(s, p, q, hi=None, tol=1e-8):
    hi = hi or 2.0 * s
    grid = [
        hi * f
        for f in (0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15, 0.08, 0.04)
    ]
    lo = None

    for g in grid:
        if feasible(s, p, q, g):
            lo = g
            break
        hi = g

    if lo is None:
        return 0.0

    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if feasible(s, p, q, mid) else (lo, mid)

    return lo
