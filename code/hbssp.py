"""
hbssp.py -- SSP coefficient of variable step-size multistep multistage
(Hermite-Birkhoff type) methods whose internal stages are a FIXED one-step
explicit Runge-Kutta method.

Method (step n -> n+1, step size h = h_n):

    Y = e*y_n + h*A*F(Y)                       (s fixed RK stages, Y_1 = y_n)
    y_{n+1} = d_0*y_n + sum_{j=1}^{k-1} ( d_j*y_{n-j} + h*e_j*F(y_{n-j}) )
                      + h * sum_{i=1}^{s} b_i*F(Y_i)

Past points: t_{n-j} = t_n - tau_j*h,  tau_j = (h_{n-1}+...+h_{n-j})/h_n.

Unknowns  x = [d_0, d_1..d_{k-1}, e_1..e_{k-1}, b_1..b_s]  (only these depend
on the step-size ratios).  With A fixed:

* every order condition is LINEAR in x (B-series, one equation per rooted
  tree with |t| <= p, plus consistency sum(d) = 1);
* for a fixed r > 0 the canonical Shu-Osher (SSP) conditions are LINEAR in x:
      e_j >= 0,  d_j - r e_j >= 0                    (j >= 1)
      b^T (I + rA)^{-1} >= 0
      d_0 - r b^T (I + rA)^{-1} 1 >= 0
  provided the stages themselves are SSP at r:
      (I + rA)^{-1} 1 >= 0,  (I + rA)^{-1} A >= 0.

So C(omega) = max{ r : LP(r) feasible } is found by bisection on r.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog

# Rooted trees


def _canon(t):
    return tuple(sorted(_canon(c) for c in t))


def _graft(t):
    """All trees obtained by attaching one leaf to some node of t."""
    out = [tuple(list(t) + [()])]  # leaf on the root
    for i, c in enumerate(t):
        for g in _graft(c):
            out.append(tuple(list(t[:i]) + [g] + list(t[i + 1 :])))
    return out


@lru_cache(maxsize=None)
def trees_of_order(n: int):
    if n == 1:
        return ((),)
    s = set()
    for t in trees_of_order(n - 1):
        for g in _graft(t):
            s.add(_canon(g))
    return tuple(sorted(s))


def trees_up_to(p: int):
    return [t for n in range(1, p + 1) for t in trees_of_order(n)]


@lru_cache(maxsize=None)
def order(t) -> int:
    return 1 + sum(order(c) for c in t)


@lru_cache(maxsize=None)
def gamma(t) -> int:
    g = order(t)
    for c in t:
        g *= gamma(c)
    return g


# Fixed internal stages


class Stages:
    """Explicit RK stages given by a strictly lower-triangular Butcher A."""

    def __init__(self, A, name="stages"):
        self.A = np.asarray(A, dtype=float)
        self.s = self.A.shape[0]
        self.name = name
        self._cache = {}

    def phi_prime(self, t):
        """Elementary weights of h*F(Y_i) (vector over stages)."""
        if t in self._cache:
            return self._cache[t]
        v = np.ones(self.s)
        for c in t:
            v = v * (self.A @ self.phi_prime(c))
        self._cache[t] = v
        return v

    def ssp_ok(self, r, tol=1e-12):
        if r == 0:
            return True
        M = np.linalg.inv(np.eye(self.s) + r * self.A)
        return (M @ np.ones(self.s) >= -tol).all() and (M @ self.A >= -tol).all()

    def r_max(self, hi=50.0, tol=1e-10):
        """Largest r for which the stages alone are SSP (inf for 1 stage)."""
        if self.s == 1:
            return math.inf
        lo = 0.0
        if self.ssp_ok(hi):
            return hi
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self.ssp_ok(mid) else (lo, mid)
        return lo


def shu_osher_tracker(s):
    """Helper to build Butcher (A, b) from a Shu-Osher style algorithm."""

    class T:
        def __init__(self):
            self.stages = []

        def u(self):
            v = np.zeros(s + 1)
            v[0] = 1.0
            return v

        def F(self, q):
            self.stages.append(q.copy())
            v = np.zeros(s + 1)
            v[len(self.stages)] = 1.0
            return v

        def butcher(self, unew):
            assert len(self.stages) == s
            A = np.array([st[1:] for st in self.stages])
            return A, unew[1:]

    return T()


def ssprk104():
    """Ketcheson's SSPRK(10,4), C = 6.  Returns (Stages, b)."""
    T = shu_osher_tracker(10)
    q1 = T.u()
    q2 = T.u()
    for _ in range(5):
        q1 = q1 + T.F(q1) / 6.0
    q2 = q2 / 25.0 + 9.0 / 25.0 * q1
    q1 = 15.0 * q2 - 5.0 * q1
    for _ in range(4):
        q1 = q1 + T.F(q1) / 6.0
    unew = q2 + 3.0 / 5.0 * q1 + T.F(q1) / 10.0
    A, b = T.butcher(unew)

    return Stages(A, "SSPRK(10,4) stages"), b


def euler_chain(s, kappa):
    """Stages Y_{i+1} = Y_i + (h/kappa) F(Y_i): c_i = (i-1)/kappa, r_RK = kappa."""
    A = np.zeros((s, s))
    for i in range(1, s):
        A[i, :i] = 1.0 / kappa
    return Stages(A, f"Euler chain s={s}, kappa={kappa:g}")


def lmm_stage():
    """Single trivial stage Y_1 = y_n: the method reduces to an explicit LMM."""
    return Stages(np.zeros((1, 1)), "LMM")


# Order conditions and SSP LP


def taus_from_ratios(rho):
    """rho_i = h_{n-i}/h_n (i = 1..k-1)  ->  tau_j = sum_{i<=j} rho_i."""
    return np.cumsum(np.asarray(rho, dtype=float))


def order_system(st: Stages, k: int, p: int, rho):
    """Linear equality system  Aeq x = beq  for order p.

    x = [d_0, d_1..d_{k-1}, e_1..e_{k-1}, b_1..b_s]
    """
    taus = taus_from_ratios(rho) if k > 1 else np.zeros(0)
    km1, s = k - 1, st.s
    n = 1 + 2 * km1 + s
    rows, rhs = [], []
    row = np.zeros(n)
    row[: 1 + km1] = 1.0  # consistency: sum d = 1
    rows.append(row)
    rhs.append(1.0)

    for t in trees_up_to(p):
        q, g = order(t), gamma(t)
        row = np.zeros(n)
        for j in range(km1):
            row[1 + j] = (-taus[j]) ** q
            row[1 + km1 + j] = q * (-taus[j]) ** (q - 1)
        row[1 + 2 * km1 :] = g * st.phi_prime(t)
        rows.append(row)
        rhs.append(1.0)

    return np.array(rows), np.array(rhs)


def ssp_inequalities(st: Stages, k: int, r: float):
    """Return (Aub, bub) with Aub x <= bub encoding the SSP conditions at r."""
    km1, s = k - 1, st.s
    n = 1 + 2 * km1 + s
    M = np.linalg.inv(np.eye(s) + r * st.A)
    rows = []

    for j in range(km1):  # e_j >= 0 ; d_j - r e_j >= 0
        row = np.zeros(n)
        row[1 + km1 + j] = -1.0
        rows.append(row)
        row = np.zeros(n)
        row[1 + j] = -1.0
        row[1 + km1 + j] = r
        rows.append(row)

    # b^T M >= 0   <=>  -(M^T b) <= 0
    for i in range(s):
        row = np.zeros(n)
        row[1 + 2 * km1 :] = -M[:, i]
        rows.append(row)

    # d_0 - r b^T M 1 >= 0
    row = np.zeros(n)
    row[0] = -1.0
    row[1 + 2 * km1 :] = r * (M @ np.ones(s))
    rows.append(row)

    return np.array(rows), np.zeros(len(rows))


def feasible(st, k, p, rho, r, return_x=False):
    if not st.ssp_ok(r):
        return (False, None) if return_x else False

    Aeq, beq = order_system(st, k, p, rho)
    Aub, bub = ssp_inequalities(st, k, r)
    n = Aeq.shape[1]

    res = linprog(
        np.zeros(n),
        A_ub=Aub,
        b_ub=bub,
        A_eq=Aeq,
        b_eq=beq,
        bounds=[(None, None)] * n,
        method="highs",
    )
    ok = res.status == 0
    if return_x:
        return ok, (res.x if ok else None)

    return ok


def ssp_coefficient(st, k, p, rho=None, r_hi=None, tol=1e-7):
    """Optimal SSP coefficient C (and coefficients x) for given step ratios."""
    if rho is None:
        rho = np.ones(k - 1)
    if not feasible(st, k, p, rho, 0.0):
        return 0.0, None
    if r_hi is None:
        r_hi = min(st.r_max(), float(st.s) + 1e-9)
    lo, hi = 0.0, r_hi
    if feasible(st, k, p, rho, hi):
        lo = hi
    else:
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if feasible(st, k, p, rho, mid):
                lo = mid
            else:
                hi = mid

    _, x = feasible(st, k, p, rho, lo, return_x=True)

    return lo, x


def unpack(x, k, s):
    km1 = k - 1
    return dict(
        d0=x[0], d=x[1 : 1 + km1], e=x[1 + km1 : 1 + 2 * km1], b=x[1 + 2 * km1 :]
    )


# Time stepping with the method (for convergence tests)


def step(f, st: Stages, coeffs, k, h, y_hist, f_hist):
    """One step.  y_hist[0] = y_n, y_hist[j] = y_{n-j}; same for f_hist."""
    s = st.s
    Y = [None] * s
    FY = [None] * s

    for i in range(s):
        Y[i] = (
            y_hist[0] + h * sum(st.A[i, j] * FY[j] for j in range(i))
            if i > 0
            else y_hist[0].copy()
        )
        FY[i] = f(Y[i]) if i > 0 else f_hist[0]

    c = coeffs
    ynew = c["d0"] * y_hist[0]
    for j in range(k - 1):
        ynew = ynew + c["d"][j] * y_hist[j + 1] + h * c["e"][j] * f_hist[j + 1]
    for i in range(s):
        ynew = ynew + h * c["b"][i] * FY[i]

    return ynew
