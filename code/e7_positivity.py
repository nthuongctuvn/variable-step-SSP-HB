"""Initial states and domains for positivity-preserving Euler tests."""

import numpy as np

import pp_euler as E


def init(case, N):
    if case == "acc":
        xl, xr, T, bc = 0.0, 2 * np.pi, 0.1, "periodic"
        xe = np.linspace(xl, xr, N + 1)
        dx = xe[1] - xe[0]
        rb = 1 + 0.9999 * (np.cos(xe[:-1]) - np.cos(xe[1:])) / dx
        U0 = np.array([rb, rb * 1.0, 1.0 / (g - 1) + 0.5 * rb])
    elif case == "r123":
        xl, xr, T, bc = -1.0, 1.0, 0.6, "transmissive"
        x = xl + (np.arange(N) + 0.5) * (xr - xl) / N
        rho = 7 + 0 * x
        u = np.where(x < 0, -1.0, 1.0)
        p = 0.2 + 0 * x
        U0 = np.array([rho, rho * u, p / (g - 1) + 0.5 * rho * u**2])
    elif case == "leblanc":
        xl, xr, T, bc = -10.0, 10.0, 1e-4, "transmissive"
        x = xl + (np.arange(N) + 0.5) * (xr - xl) / N
        rho = np.where(x < 0, 2.0, 1e-3)
        u = 0 * x
        p = np.where(x < 0, 1e9, 1.0)
        U0 = np.array([rho, rho * u, p / (g - 1) + 0.5 * rho * u**2])
    elif case == "sedov":
        xl, xr, T, bc = -2.0, 2.0, 1e-3, "transmissive"
        dx = (xr - xl) / N
        rho = np.ones(N)
        m = np.zeros(N)
        En = 1e-12 * np.ones(N)
        En[N // 2] = 3200000 / dx
        U0 = np.array([rho, m, En])

    return U0, T, xl, xr, bc


g = E.g
