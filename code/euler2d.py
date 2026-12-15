"""2D Euler equations, finite-difference WENO5-Z with global Lax-Friedrichs flux
splitting in each direction (dimension by dimension), as in the one-dimensional
discretization.

State U has shape (4, Ny, Nx): rho, rho u, rho v, E.
Delta t_FE(U) = LAM / (ax/dx + ay/dy).

Problems
  vortex  : isentropic vortex (Shu 1998), periodic [0,10]^2,
             exact solution = translation by (t, t).
  riemann : Lax-Liu configuration 3 on [0,1]^2 (four shocks interacting),
             transmissive, T = 0.3.
"""

import numpy as np

import phase4 as P

g = 1.4
LAM = 0.5
NG = 3


def prim(U):
    rho = U[0]
    u = U[1] / rho
    v = U[2] / rho
    p = (g - 1) * (U[3] - 0.5 * rho * (u * u + v * v))
    return rho, u, v, p


def flux_x(U, rho, u, v, p):
    return np.array([U[1], U[1] * u + p, U[1] * v, u * (U[3] + p)])


class Euler2D:
    def __init__(self, N, L, bc):
        self.N, self.L, self.bc = N, L, bc
        self.dx = L / N

    def _pad(self, U):  # pad along last axis
        if self.bc == "periodic":
            return np.concatenate([U[..., -NG:], U, U[..., :NG]], axis=-1)
        return np.concatenate(
            [np.repeat(U[..., :1], NG, -1), U, np.repeat(U[..., -1:], NG, -1)], axis=-1
        )

    def _dflux(self, U, alpha):
        """-(d/dx) of the WENO-LF flux along the last axis,
        for state U (4, ., .) in x-orientation.
        """
        Ug = self._pad(U)
        rho, u, v, p = prim(Ug)
        f = flux_x(Ug, rho, u, v, p)
        fp, fm = 0.5 * (f + alpha * Ug), 0.5 * (f - alpha * Ug)
        fh = P.weno_left(fp) + P.weno_right(fm)
        return (-(fh - np.roll(fh, 1, axis=-1)) / self.dx)[..., NG:-NG]

    def alphas(self, U):
        rho, u, v, p = prim(U)
        c = np.sqrt(g * np.abs(p) / rho)
        return float((np.abs(u) + c).max()), float((np.abs(v) + c).max())

    def F(self, U):
        ax, ay = self.alphas(U)
        dX = self._dflux(U, ax)

        # y direction: swap axes so y is last and (rho u, rho v) exchange roles
        Uy = U[[0, 2, 1, 3]].swapaxes(1, 2)
        dY = self._dflux(Uy, ay)[[0, 2, 1, 3]].swapaxes(1, 2)
        return dX + dY

    def dtfe(self, U):
        ax, ay = self.alphas(U)
        return LAM / (ax / self.dx + ay / self.dx)

    @staticmethod
    def admissible(U):
        if not np.all(np.isfinite(U)) or np.any(U[0] <= 0):
            return False
        with np.errstate(all="ignore"):
            p = prim(U)[-1]
        return bool(np.all(np.isfinite(p)) and np.all(p > 0))

    def Fa(self, U):
        return self.F(U), self.dtfe(U)


def vortex_state(N, t, beta=5.0):
    L = 10.0
    dx = L / N
    x = (np.arange(N) + 0.5) * dx
    X, Y = np.meshgrid(x, x)  # X varies along last axis
    xc = (5.0 + t) % L
    yc = (5.0 + t) % L
    dxv = (X - xc + L / 2) % L - L / 2
    dyv = (Y - yc + L / 2) % L - L / 2
    r2 = dxv**2 + dyv**2
    e = np.exp(0.5 * (1 - r2))
    u = 1.0 - beta / (2 * np.pi) * e * dyv
    v = 1.0 + beta / (2 * np.pi) * e * dxv
    Tm = 1.0 - (g - 1) * beta**2 / (8 * g * np.pi**2) * e**2
    rho = Tm ** (1 / (g - 1))
    p = rho**g

    return np.array([rho, rho * u, rho * v, p / (g - 1) + 0.5 * rho * (u * u + v * v)])


def riemann3_state(N):
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    X, Y = np.meshgrid(x, x)
    rho = np.empty_like(X)
    u = np.zeros_like(X)
    v = np.zeros_like(X)
    p = np.empty_like(X)
    q1 = (X >= 0.5) & (Y >= 0.5)
    q2 = (X < 0.5) & (Y >= 0.5)
    q3 = (X < 0.5) & (Y < 0.5)
    q4 = (X >= 0.5) & (Y < 0.5)
    rho[q1], p[q1] = 1.5, 1.5
    rho[q2], u[q2], p[q2] = 0.5323, 1.206, 0.3
    rho[q3], u[q3], v[q3], p[q3] = 0.138, 1.206, 1.206, 0.029
    rho[q4], v[q4], p[q4] = 0.5323, 1.206, 0.3

    return np.array([rho, rho * u, rho * v, p / (g - 1) + 0.5 * rho * (u * u + v * v)])


def setup(name, N):
    if name == "vortex":
        return Euler2D(N, 10.0, "periodic"), vortex_state(N, 0.0), 2.0
    return Euler2D(N, 1.0, "transmissive"), riemann3_state(N), 0.3
