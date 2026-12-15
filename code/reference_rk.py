"""RK recipe used to generate the fine-grid 2D Riemann reference;
not a benchmark integrator.
"""

import numpy as np

C_RK = 6.0


def rk_step_c(Fa, y, fy, dy, hmax, sigma, st, cap=np.inf, certify=True):
    """One certified SSPRK(10,4) step from y (fy, dy known).

    Returns y_new, h, f_new, d_new.
    """
    D = dy

    while True:
        h = min(hmax, sigma * C_RK * D, cap)
        dmin = [dy]
        q1 = y.copy()
        q2 = y.copy()
        f = fy

        for i in range(5):
            if i > 0:
                f, d = Fa(q1)
                st["nf"] += 1
                dmin.append(d)
            q1 = q1 + h / 6 * f

        q2 = q2 / 25 + 9 / 25 * q1
        q1 = 15 * q2 - 5 * q1

        for _ in range(4):
            f, d = Fa(q1)
            st["nf"] += 1
            dmin.append(d)
            q1 = q1 + h / 6 * f

        f, d = Fa(q1)
        st["nf"] += 1
        dmin.append(d)
        ynew = q2 + 3 / 5 * q1 + h / 10 * f
        Dstep = min(dmin)
        if not (h <= C_RK * Dstep * (1 + 1e-12)):
            st["violations"] += 1
        if (not certify) or h <= C_RK * Dstep * (1 + 1e-12) or not np.isfinite(Dstep):
            fn, dn = Fa(ynew)
            st["nf"] += 1
            return ynew, h, fn, dn

        st["violations"] -= 1
        st["rejected"] += 1
        D = Dstep


def _stats(monitor):
    return {
        "nf": 0,
        "steps": 0,
        "rejected": 0,
        "restarts": 0,
        "violations": 0,
        "after_step": monitor or (lambda y: None),
    }


def run_rk_c(Fa, y0, T, sigma, monitor=None, certify=True):
    st = _stats(monitor)
    f, d = Fa(y0)
    st["nf"] += 1
    y, t = y0, 0.0
    while T - t > 1e-14 * max(1.0, T):
        y, h, f, d = rk_step_c(Fa, y, f, d, T - t, sigma, st, certify=certify)
        t += h
        st["steps"] += 1
        st["after_step"](y)
    return y, st
