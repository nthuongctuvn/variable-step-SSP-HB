"""Positivity-preserving finite-volume WENO5-Z for the 1D Euler equations.

Cell averages U (3 x N).  Component-wise WENO5-Z reconstruction of the conserved
variables at the cell edges, the Zhang-Shu (2010) positivity-preserving scaling
limiter, and the global Lax-Friedrichs flux.  With N = 4 Gauss-Lobatto points
the end-point weight is w = 1/12, and forward Euler keeps all cell averages
admissible (rho > 0, p > 0) when

    dt * alpha / dx <= w,
    alpha = max(|u| + c) over cell averages and limited edge values.

Hence Delta t_FE(U) = w * dx / alpha(U): a state-dependent forward-Euler bound
(Theorem 1).
"""

import numpy as np

import phase4 as P

g = 1.4
W = 1.0 / 12.0
NG = 4


def prim(U):
    rho = U[0]
    u = U[1] / rho
    p = (g - 1) * (U[2] - 0.5 * U[1] ** 2 / rho)
    return rho, u, p


def pressure(U):
    return (g - 1) * (U[2] - 0.5 * U[1] ** 2 / U[0])


def admissible(U):
    if not np.all(np.isfinite(U)) or np.any(U[0] <= 0):
        return False
    with np.errstate(all="ignore"):
        p = pressure(U)
    return bool(np.all(np.isfinite(p)) and np.all(p > 0))


class Solver:
    def __init__(self, N, xl, xr, bc="transmissive", limiter=True, eps=1e-13):
        self.N, self.xl, self.xr = N, xl, xr
        self.dx = (xr - xl) / N
        self.bc, self.limiter, self.eps = bc, limiter, eps

        self.stats = dict(
            calls=0,
            limited_cells=0,
            min_rho=np.inf,
            min_p=np.inf,
            alpha_hist=[],
            nonfinite=0,
        )

    def pad(self, U):
        if self.bc == "periodic":
            return np.concatenate([U[:, -NG:], U, U[:, :NG]], axis=1)
        return np.concatenate(
            [np.repeat(U[:, :1], NG, 1), U, np.repeat(U[:, -1:], NG, 1)], axis=1
        )

    def reconstruct(self, U):
        """Limited edge values for cells -1 .. N
        (one ghost cell on each side), and alpha.
        """
        Ug = self.pad(U)
        UR = P.weno_left(Ug)  # value at i+1/2 from cell i  (right edge of cell i)
        UL = np.roll(
            P.weno_right(Ug), 1, axis=1
        )  # value at i-1/2 from cell i (left edge of cell i)
        sl = slice(NG - 1, NG + self.N + 1)
        Ub, UL, UR = Ug[:, sl], UL[:, sl], UR[:, sl]
        nlim = 0
        if self.limiter:
            UL, UR, nlim = self.zhang_shu(Ub, UL, UR)
        a = 0.0
        for V in (Ub, UL, UR):
            rho, u, p = prim(V)
            a = max(a, float(np.max(np.abs(u) + np.sqrt(g * np.maximum(p, 0.0) / rho))))

        return Ub, UL, UR, a, nlim

    def zhang_shu(self, Ub, UL, UR):
        eps_r = min(self.eps, float(Ub[0].min()))
        eps_p = min(self.eps, float(pressure(Ub).min()))
        Us = (Ub - W * (UL + UR)) / (1 - 2 * W)  # implied interior value

        # 1) density
        rmin = np.minimum(np.minimum(UL[0], UR[0]), Us[0])
        th1 = np.ones_like(rmin)
        bad = rmin < eps_r
        th1[bad] = np.minimum(1.0, (Ub[0, bad] - eps_r) / (Ub[0, bad] - rmin[bad]))
        nlim = int(bad.sum())
        UL = UL.copy()
        UR = UR.copy()
        UL[0] = Ub[0] + th1 * (UL[0] - Ub[0])
        UR[0] = Ub[0] + th1 * (UR[0] - Ub[0])
        Us[0] = Ub[0] + th1 * (Us[0] - Ub[0])

        # Pressure bound for each of UL, UR and Us along Ub + s (V - Ub).
        th2 = np.ones(Ub.shape[1])

        for V in (UL, UR, Us):
            pv = pressure(V)
            bad = ~(pv >= eps_p)
            if not bad.any():
                continue

            lo = np.zeros(bad.sum())
            hi = np.ones(bad.sum())
            B, D = Ub[:, bad], V[:, bad] - Ub[:, bad]

            for _ in range(50):
                mid = 0.5 * (lo + hi)
                ok = pressure(B + mid * D) >= eps_p
                lo = np.where(ok, mid, lo)
                hi = np.where(ok, hi, mid)

            th2[bad] = np.minimum(th2[bad], lo)

        nlim += int((th2 < 1).sum())
        UL = Ub + th2 * (UL - Ub)
        UR = Ub + th2 * (UR - Ub)

        return UL, UR, nlim

    @staticmethod
    def flux(V):
        rho, u, p = prim(V)
        return np.array([V[1], V[1] * u + p, u * (V[2] + p)])

    def F(self, U):
        st = self.stats
        st["calls"] += 1
        rho, u, p = prim(U)
        st["min_rho"] = min(st["min_rho"], float(rho.min()))
        st["min_p"] = min(st["min_p"], float(p.min()))
        if not np.all(np.isfinite(U)):
            st["nonfinite"] += 1
        Ub, UL, UR, a, nlim = self.reconstruct(U)
        st["limited_cells"] += nlim
        st["alpha_hist"].append(a)

        # interfaces between padded cells j and j+1, j = 0..N  (cell -1|0, ..., N-1|N)
        Rm, Lp = UR[:, :-1], UL[:, 1:]
        Fh = 0.5 * (self.flux(Rm) + self.flux(Lp)) - 0.5 * a * (Lp - Rm)

        return -(Fh[:, 1:] - Fh[:, :-1]) / self.dx

    admissible = staticmethod(admissible)

    def Fa(self, U):
        f = self.F(U)
        a = self.stats["alpha_hist"][-1]
        return f, W * self.dx / a if a > 0 else (np.inf if a == 0 else np.nan)

    def alpha(self, U):
        return self.reconstruct(U)[3]

    def dtfe(self, states, h=0.0):
        return W * self.dx / max(self.alpha(U) for U in states)
