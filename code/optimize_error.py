"""Secondary optimisation of the k=2, s=7, order-5 table:
for every ratio q, among methods with SSP coefficient C >= 0.95 * C_max(q), minimise
the principal (order-6) error norm
    A6 = || ( Psi_{n+1}(t) - 1/gamma(t) ) / sigma(t) ||_2 ,   |t| = 6   (20 trees),
which are the coefficients of h^6 F(t) in the local error (B-series).
Fixed r = 0.95 * C_max: in canonical Shu-Osher variables (P, Q >= 0, rows sum to 1)
the SSP condition C >= r holds automatically, so the problem is
    min A6^2  s.t.  order conditions |t| <= 5,  0 <= u <= 1 (row-normalised).
Starts: the current table entry re-expressed at r, plus random feasible points.
Coefficient-coordinate utilities and order-six error norm."""

import json
import sys
import time
from math import factorial
from collections import Counter

import numpy as np
from scipy.optimize import minimize

import msrk_so as MS
import hbssp as H

FRAC = 0.95
s, p, k = 7, 5, 2
M = MS.MSRKSO(k, s, p)
MS._prep(M)
T6 = list(H.trees_of_order(6))


def sigma_t(t):
    c = Counter(t)
    v = 1
    for child, mult in c.items():
        v *= sigma_t(child) ** mult * factorial(mult)
    return v


def psi_last(S, T, tau, trees):
    m = S.shape[0]
    tau_in = np.array([tau, 0.0])
    cache = {}

    def psi(t):
        if t in cache:
            return cache[t]
        q, g = H.order(t), H.gamma(t)
        pp = np.ones(m)
        for c in t:
            pp = pp * psi(c)
        v = S @ ((-tau_in) ** q / g) + T @ pp
        v[0] = (-tau) ** q / g
        cache[t] = v
        return v

    return np.array([psi(t)[-1] for t in trees])


def A6_of_ST(S, T, q):
    ps = psi_last(S, T, 1 / q, T6)
    return float(
        np.linalg.norm(
            [(ps[i] - 1 / H.gamma(t)) / sigma_t(t) for i, t in enumerate(T6)]
        )
    )


def u_from_ST(S, T, r):
    Mi = np.linalg.inv(np.eye(M.m) + r * T)
    P, Q = r * Mi @ T, Mi @ S
    return np.array([P[i, c] if kind == "P" else Q[i, c] for (i, kind, c) in M.slots])


def solve(q, r, u0):
    taus = np.array([1 / q])

    def ST(u):
        z = MS.z_from_u(M, u, r)
        return M.ST(z[:-1], z[-1])

    def obj(u):
        S, T = ST(u)
        return 1e6 * A6_of_ST(S, T, q) ** 2

    eq = lambda u: M.residuals(MS.z_from_u(M, u, r), taus)

    res = minimize(
        obj,
        u0,
        method="SLSQP",
        bounds=[(0, 1)] * M.nvar,
        constraints=[{"type": "eq", "fun": eq}],
        options={"maxiter": 500, "ftol": 1e-14},
    )
    u = res.x
    if np.abs(eq(u)).max() > 1e-11:  # polish feasibility if SLSQP left a tiny residual
        ok, u = MS.feasible_at(M, taus, r, u)
        if not ok:
            return None

    S, T = ST(u)

    return u, A6_of_ST(S, T, q)
