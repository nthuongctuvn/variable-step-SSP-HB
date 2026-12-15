"""Work-precision at the SSP step limit for 1D Euler (Sod, Shu-Osher).
FD WENO5-Z + global Lax-Friedrichs splitting, dtFE = 0.5 dx / max(|u|+c).
Every method runs at sigma = 0.9 of its own SSP limit; total L1 density error against a
reference on N_REF cells (SSPRK(10,4), sigma = 0.5), sampled at coarse cell centres
(average of the two neighbouring fine points)."""

import json
import sys
import time

import numpy as np

import phase4 as P

g = 1.4
LAM = 0.5
NG = 3
N_REF = 12800


def prim(U):
    rho = U[0]
    u = U[1] / rho
    p = (g - 1) * (U[2] - 0.5 * rho * u**2)
    return rho, u, p


def make(N, xl, xr):
    dx = (xr - xl) / N

    def F(U):
        Ug = np.concatenate(
            [np.repeat(U[:, :1], NG, 1), U, np.repeat(U[:, -1:], NG, 1)], axis=1
        )
        rho, u, p = prim(Ug)
        f = np.array([rho * u, rho * u**2 + p, u * (Ug[2] + p)])
        alpha = (np.abs(u) + np.sqrt(g * np.abs(p) / rho)).max()
        fp, fm = 0.5 * (f + alpha * Ug), 0.5 * (f - alpha * Ug)
        fh = P.weno_left(fp) + P.weno_right(fm)
        return (-(fh - np.roll(fh, 1, axis=1)) / dx)[:, NG:-NG]

    def dtfe(states, h):
        m = 0.0
        for U in states:
            rho, u, p = prim(U)
            m = max(m, (np.abs(u) + np.sqrt(g * np.abs(p) / rho)).max())
        return LAM * dx / m

    return F, dtfe


def setup(name, N):
    if name == "sod":
        xl, xr, T = 0.0, 1.0, 0.2
        x = xl + (np.arange(N) + 0.5) * (xr - xl) / N
        rho = np.where(x < 0.5, 1.0, 0.125)
        u = 0 * x
        p = np.where(x < 0.5, 1.0, 0.1)
    else:
        xl, xr, T = -5.0, 5.0, 1.8
        x = xl + (np.arange(N) + 0.5) * (xr - xl) / N
        rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
        u = np.where(x < -4, 2.629369, 0.0)
        p = np.where(x < -4, 10.33333, 1.0)

    U0 = np.array([rho, rho * u, p / (g - 1) + 0.5 * rho * u**2])

    return U0, T, make(N, xl, xr)


def setup_c(name, N):
    U0, T, _ = setup(name, N)
    xl, xr = (0.0, 1.0) if name == "sod" else (-5.0, 5.0)
    F, dtfe = make(N, xl, xr)

    def Fa(U):
        return F(U), dtfe([U], 0.0)

    def admissible(U):
        if not np.all(np.isfinite(U)) or np.any(U[0] <= 0):
            return False
        with np.errstate(all="ignore"):
            p = prim(U)[-1]
        return bool(np.all(np.isfinite(p)) and np.all(p > 0))

    Fa.admissible = admissible

    return U0, T, Fa
