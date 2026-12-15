"""WENO reconstruction, SSPRK reference integration, and coefficient loading."""

import json
import time
from pathlib import Path

import numpy as np

import hbssp as H

C_RK = 6.0

# WENO5-Z reconstruction (Borges et al. 2008), periodic arrays


def _wz(vm2, vm1, v0, vp1, vp2, eps=1e-40):
    q0 = (2 * vm2 - 7 * vm1 + 11 * v0) / 6
    q1 = (-vm1 + 5 * v0 + 2 * vp1) / 6
    q2 = (2 * v0 + 5 * vp1 - vp2) / 6

    b0 = 13 / 12 * (vm2 - 2 * vm1 + v0) ** 2 + 0.25 * (vm2 - 4 * vm1 + 3 * v0) ** 2
    b1 = 13 / 12 * (vm1 - 2 * v0 + vp1) ** 2 + 0.25 * (vm1 - vp1) ** 2
    b2 = 13 / 12 * (v0 - 2 * vp1 + vp2) ** 2 + 0.25 * (3 * v0 - 4 * vp1 + vp2) ** 2

    t5 = np.abs(b0 - b2)
    a0 = 0.1 * (1 + (t5 / (b0 + eps)) ** 2)
    a1 = 0.6 * (1 + (t5 / (b1 + eps)) ** 2)
    a2 = 0.3 * (1 + (t5 / (b2 + eps)) ** 2)

    return (a0 * q0 + a1 * q1 + a2 * q2) / (a0 + a1 + a2)


def weno_left(v):  # value at i+1/2 from the left (for positive wave speed)
    r = lambda s: np.roll(v, s, axis=-1)
    return _wz(r(2), r(1), v, r(-1), r(-2))


def weno_right(v):  # value at i+1/2 from the right (negative wave speed)
    r = lambda s: np.roll(v, s, axis=-1)
    return _wz(r(-3), r(-2), r(-1), v, r(1))


# Time integrators


def ssprk104(F, y, h):
    q1 = y.copy()
    q2 = y.copy()
    for _ in range(5):
        q1 = q1 + h / 6 * F(q1)

    q2 = q2 / 25 + 9 / 25 * q1
    q1 = 15 * q2 - 5 * q1

    for _ in range(4):
        q1 = q1 + h / 6 * F(q1)
    return q2 + 3 / 5 * q1 + h / 10 * F(q1)


def rk_h(y, dtfe, sigma, hmax):
    h = min(hmax, sigma * C_RK * dtfe([y], 0.0))
    for _ in range(3):
        h = min(hmax, sigma * C_RK * dtfe([y], h))
    return h


def finish_rk(F, y, t, T, dtfe, sigma, stats):
    """Take SSPRK(10,4) steps from t to exactly T."""
    while T - t > 1e-14:
        h = rk_h(y, dtfe, sigma, T - t)
        y = ssprk104(F, y, h)
        stats["nf"] += 10
        t += h
        stats["after_step"](y)
    return y


class HBTable(dict):
    """Coefficient lookup with derived matrices and canonical weights."""

    pass


def load_table(s=7, suffix="_fine_pol"):
    with (
        Path(__file__).resolve().parents[1]
        / "configs"
        / f"table_k2_s{s}_p5{suffix}.json"
    ).open() as f:
        t = json.load(f)

    tab = HBTable(
        {
            round(q, 6): (np.array(S), np.array(T), C)
            for q, S, T, C in zip(t["q"], t["S"], t["T"], t["C"])
        }
    )
    tab.canonical = {}
    if t.get("representation") == "canonical-binary64-dyadic-v1":
        from fractions import Fraction

        for q, P, Q, r in zip(t["q"], t["P"], t["Q"], t["C"]):
            P, Q = np.array(P), np.array(Q)
            if not (
                np.isfinite(r)
                and r > 0
                and np.all(np.isfinite(P))
                and np.all(np.isfinite(Q))
                and np.all(P >= 0)
                and np.all(Q >= 0)
                and np.all(np.triu(P) == 0)
            ):
                raise ValueError("invalid canonical coefficients")
            if (
                any(
                    sum(Fraction(float(x)) for x in np.r_[a, b]) != 1
                    for a, b in zip(P, Q)
                )
                or not np.array_equal(Q[:2], np.eye(2))
                or np.any(P[:2])
            ):
                raise ValueError("invalid canonical row sums or inputs")

            tab.canonical[q] = (P, Q, r)

    return tab


def hb_step(F, S, T, h, yp, yc, fp, fc):
    m = S.shape[0]
    w = [yp]
    Fw = [fp]
    nf = 0

    for r in range(1, m):
        v = S[r, 0] * yp + S[r, 1] * yc
        for c in range(r):
            if T[r, c] != 0:
                v = v + h * T[r, c] * Fw[c]
        w.append(v)
        if r == 1:
            Fw.append(fc)
        elif r < m - 1:
            Fw.append(F(v))
            nf += 1

    return w[-1], nf


def new_stats(monitor):
    st = {"nf": 0, "steps": 0, "after_step": monitor or (lambda y: None)}
    return st


def run_rk(F, y0, T, dtfe, sigma, monitor=None):
    st = new_stats(monitor)
    y = finish_rk(F, y0, 0.0, T, dtfe, sigma, st)
    return y, st
