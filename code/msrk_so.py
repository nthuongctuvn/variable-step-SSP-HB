"""
msrk_so.py -- optimiser for variable step-size SSP multistep multistage (HB/MSRK)
methods in CANONICAL SHU-OSHER variables.

For a fixed r, write the GLM  w = S x + h T F(w)  as
    w = Q x + P (w + (h/r) F(w)),     P >= 0, Q >= 0,  P 1 + Q 1 = 1,
which gives  T = (I-P)^{-1} P / r,   S = (I-P)^{-1} Q.
The SSP conditions then reduce to simple bounds (P, Q >= 0) plus linear row
sums, and r is an explicit variable to maximise.  Only the order conditions
(B-series, via S and T) are nonlinear.

Row/column layout as in msrk.py:
  inputs x = [y_{n-k+1}, ..., y_{n-1}, y_n]                 (k)
  rows   w = [y_{n-k+1}, ..., y_{n-1}, Y_1=y_n, Y_2..Y_s, y_{n+1}]  (m = k-1+s+1)
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

import hbssp as H


class MSRKSO:
    def __init__(self, k, s, p):
        self.k, self.s, self.p = k, s, p
        self.km1 = k - 1
        self.m = self.km1 + s + 1
        self.trees = H.trees_up_to(p)

        # free rows: Y_2..Y_s and y_{n+1}  -> w-row indices km1+1 .. m-1
        self.rows = list(range(self.km1 + 1, self.m))
        self.slots = []  # (row, kind, col)

        for i in self.rows:
            for c in range(
                i
            ):  # P columns: all earlier w rows (past values + earlier stages)
                self.slots.append((i, "P", c))
            for l in range(k):
                self.slots.append((i, "Q", l))

        self.nvar = len(self.slots)

    def PQ(self, v):
        m, k, km1 = self.m, self.k, self.km1
        P = np.zeros((m, m))
        Q = np.zeros((m, k))
        for j in range(km1):
            Q[j, j] = 1.0
        Q[km1, k - 1] = 1.0

        for val, (i, kind, c) in zip(v, self.slots):
            if kind == "P":
                P[i, c] = val
            else:
                Q[i, c] = val

        return P, Q

    def ST(self, v, r):
        P, Q = self.PQ(v)
        Minv = np.linalg.inv(np.eye(self.m) - P)
        return Minv @ Q, Minv @ P / r

    def order_residuals_ST(self, S, T, taus):
        m, km1 = self.m, self.km1
        tau_in = np.concatenate([np.asarray(taus, float), [0.0]])
        cache = {}

        def psi(t):
            if t in cache:
                return cache[t]

            q, g = H.order(t), H.gamma(t)
            inp = (-tau_in) ** q / g
            pp = np.ones(m)
            for c in t:
                pp = pp * psi(c)
            val = S @ inp + T @ pp
            val[:km1] = (-tau_in[:km1]) ** q / g
            cache[t] = val

            return val

        return np.array([H.gamma(t) * psi(t)[m - 1] - 1.0 for t in self.trees])

    def residuals(self, z, taus):
        S, T = self.ST(z[:-1], z[-1])
        return self.order_residuals_ST(S, T, taus)

    def rowsum(self, z):
        P, Q = self.PQ(z[:-1])
        return (P.sum(1) + Q.sum(1))[self.rows] - 1.0

    def random_start(self, rng, r=None):
        v = np.zeros(self.nvar)
        for i in self.rows:
            idx = [n for n, sl in enumerate(self.slots) if sl[0] == i]

            # bias towards "Euler step from the previous stage"
            w = rng.dirichlet(np.full(len(idx), 0.3))
            v[idx] = w
        r = r if r is not None else rng.uniform(0.25, 0.7) * self.s
        return np.concatenate([v, [r]])

    def solve(self, taus, z0, maxiter=1000):
        bounds = [(0.0, 1.0)] * self.nvar + [(1e-3, float(self.s))]
        cons = [
            {"type": "eq", "fun": lambda z: self.residuals(z, taus)},
            {"type": "eq", "fun": self.rowsum},
        ]

        res = minimize(
            lambda z: -z[-1],
            z0,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": maxiter, "ftol": 1e-13},
        )
        z = res.x
        ok = (
            np.abs(self.residuals(z, taus)).max() < 1e-10
            and np.abs(self.rowsum(z)).max() < 1e-10
            and z[:-1].min() > -1e-10
        )

        return z if ok else None

    def certified_C(self, z, taus=None):
        """Independent check: SSP coefficient of the Butcher-form (S, T)."""
        S, T = self.ST(z[:-1], z[-1])
        lo, hi = 0.0, float(self.s) + 1

        while hi - lo > 1e-10:
            mid = 0.5 * (lo + hi)
            Minv = np.linalg.inv(np.eye(self.m) + mid * T)
            if (Minv @ S).min() >= -1e-11 and (Minv @ T).min() >= -1e-11:
                lo = mid
            else:
                hi = mid

        return lo

    def multistart(self, taus, n, seed=0, warm=()):
        rng = np.random.default_rng(seed)
        best = None
        for z0 in list(warm) + [self.random_start(rng) for _ in range(n)]:
            try:
                z = self.solve(taus, z0)
            except Exception:
                z = None
            if z is not None and (best is None or z[-1] > best[-1]):
                best = z
        return best


# Fixed-r feasibility by bounded nonlinear least squares + bisection on r

from scipy.optimize import least_squares


def _normalise(M, u):
    """Map nonnegative raw weights u to row-normalised P/Q variables."""
    v = np.array(u, float)
    for i in M.rows:
        idx = M._row_idx[i]
        sm = v[idx].sum()
        v[idx] = v[idx] / sm if sm > 0 else 1.0 / len(idx)
    return v


def _prep(M):
    if not hasattr(M, "_row_idx"):
        M._row_idx = {
            i: [n for n, sl in enumerate(M.slots) if sl[0] == i] for i in M.rows
        }


def feasible_at(M, taus, r, u0, tol=1e-11):
    _prep(M)
    fun = lambda u: M.residuals(np.concatenate([_normalise(M, u), [r]]), taus)

    res = least_squares(
        fun,
        u0,
        bounds=(0.0, 1.0),
        method="trf",
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
        max_nfev=4000,
    )
    u = res.x
    ok = np.abs(fun(u)).max() < tol

    return ok, u


def best_r(M, taus, u0, r_lo, r_hi, tol=1e-6):
    """Bisection on r, warm-starting each feasibility solve;
    r_lo must be feasible from u0.
    """
    ok, u = feasible_at(M, taus, r_lo, u0)
    if not ok:
        return None, None

    best_u = u

    while r_hi - r_lo > tol:
        r = 0.5 * (r_lo + r_hi)
        ok, u2 = feasible_at(M, taus, r, best_u)
        if ok:
            r_lo, best_u = r, u2
        else:
            r_hi = r

    return r_lo, best_u


def z_from_u(M, u, r):
    _prep(M)
    return np.concatenate([_normalise(M, u), [r]])
