"""Polish table entries to machine-precision order conditions while keeping the SSP
coefficient: Gauss-Newton on the strictly positive canonical Shu-Osher weights
at fixed r = C(1-1e-9). Polishing gives numerical estimates of feasible
coefficients. Canonicalize candidate tables with canonical_tables.py.

Active-set rule: if a step would push a weight below zero, the step is cut at
that boundary and the weight is frozen at zero.
"""

import json
import sys

import numpy as np

import msrk_so as MS
import optimize_error as O

M = O.M  # Model selected for the current stage count.


def certC(S, T):
    lo, hi = 0.0, 10.0
    while hi - lo > 1e-12:
        mid = (lo + hi) / 2
        Mi = np.linalg.inv(np.eye(M.m) + mid * T)
        ok = (Mi @ S).min() >= -1e-13 and (Mi @ T).min() >= -1e-13
        lo, hi = (mid, hi) if ok else (lo, mid)
    return lo


def polish(S, T, q, iters=40):
    S, T = np.array(S), np.array(T)
    r = certC(S, T) * (1 - 1e-9)
    u = O.u_from_ST(S, T, r)
    u[u < 1e-13] = 0.0
    taus = np.array([1 / q])
    res = lambda uu: M.residuals(MS.z_from_u(M, uu, r), taus)

    for _ in range(iters):
        f0 = res(u)
        if np.abs(f0).max() < 5e-16:
            break

        act = np.where(u > 0)[0]
        J = np.zeros((len(f0), len(act)))

        for c, i in enumerate(act):
            h = 1e-6 * max(u[i], 1e-4)
            h = min(h, 0.5 * u[i])
            e = np.zeros_like(u)
            e[i] = h
            J[:, c] = (res(u + e) - res(u - e)) / (2 * h)

        du = np.linalg.lstsq(J, -f0, rcond=None)[0]
        neg = du < 0
        alpha = min(1.0, np.min(-u[act][neg] / du[neg])) if neg.any() else 1.0
        u2 = u.copy()
        u2[act] += alpha * du
        u2[u2 < 1e-15] = 0.0
        if np.abs(res(u2)).max() > np.abs(f0).max() and alpha == 1.0:

            for a in [0.5, 0.25, 0.1]:
                u3 = u.copy()
                u3[act] += a * du
                u3[u3 < 1e-15] = 0.0
                if np.abs(res(u3)).max() < np.abs(f0).max():
                    u2 = u3
                    break

        u = u2

    z = MS.z_from_u(M, u, r)
    S2, T2 = M.ST(z[:-1], z[-1])

    return S2, T2, float(np.abs(res(u)).max()), certC(S2, T2)
