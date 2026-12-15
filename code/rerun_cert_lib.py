import numpy as np

import phase4 as P

a = lambda t: 1.0 + 0.75 * np.sin(np.pi * t)
A = lambda t: t + 0.75 * (1 - np.cos(np.pi * t)) / np.pi


def advect(N, LAM=0.5):
    dx = 1.0 / N
    xe = np.arange(N + 1) * dx
    avg = lambda shift: (
        np.cos(2 * np.pi * (xe[:-1] - shift)) - np.cos(2 * np.pi * (xe[1:] - shift))
    ) / (2 * np.pi * dx)

    def Fa(Y):
        u, t = Y[:-1], Y[-1]
        fh = a(t) * P.weno_left(u)
        return np.append(-(fh - np.roll(fh, 1)) / dx, 1.0), LAM * dx / a(t)

    return Fa, np.append(avg(0.0), 0.0), avg, dx
