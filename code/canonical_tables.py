"""Canonical coefficients are authoritative. Binary64 P,Q are exact dyadic
numbers with exact unit row sums; S,T are derived caches, not certificates.
This certifies SSP for the exact-arithmetic represented map, not exact order.
"""

import json
from pathlib import Path
from fractions import Fraction as F

import numpy as np

import msrk_so as MS
import optimize_error as O

DEN = 2**52
MARGIN = 1e-9


def dyadic_row(a):
    a = np.maximum(a, 0)
    a = a / a.sum()
    n = np.rint(a * DEN).astype(np.int64)
    n[np.argmax(n)] += DEN - int(n.sum())
    assert min(n) >= 0 and sum(map(int, n)) == DEN
    return n.astype(float) / DEN


def exact_ST(P, Q, r):
    p = [[F(float(x)) for x in row] for row in P]
    q = [[F(float(x)) for x in row] for row in Q]
    r = F(float(r))
    m = len(p)
    S = []
    T = []
    assert r > 0

    for i in range(m):
        assert (
            all(x >= 0 for x in p[i] + q[i])
            and sum(p[i] + q[i]) == 1
            and not any(p[i][i:])
        )
        S.append([q[i][j] + sum(p[i][k] * S[k][j] for k in range(i)) for j in range(2)])
        T.append(
            [p[i][j] / r + sum(p[i][k] * T[k][j] for k in range(i)) for j in range(m)]
        )

    return S, T


def canonicalize(S, T, C, q):
    S, T = np.asarray(S), np.asarray(T)
    m = len(S)
    r = float(C * (1 - MARGIN))
    M = MS.MSRKSO(2, m - 2, 5)
    MS._prep(M)
    O.M = M
    u = O.u_from_ST(S, T, r)
    u[u < 1e-13] = 0

    # Existing polishing strategy (active positive weights, normalised rows).
    res = lambda a: M.residuals(MS.z_from_u(M, a, r), np.array([1 / q]))

    for _ in range(40):
        f = res(u)
        if np.max(abs(f)) < 5e-16:
            break

        act = np.flatnonzero(u > 0)
        J = np.empty((len(f), len(act)))

        for j, i in enumerate(act):
            h = min(1e-6 * max(u[i], 1e-4), 0.5 * u[i])
            v = np.zeros_like(u)
            v[i] = h
            J[:, j] = (res(u + v) - res(u - v)) / (2 * h)

        du = np.linalg.lstsq(J, -f, rcond=None)[0]
        neg = du < 0
        a = min(1.0, min(-u[act][neg] / du[neg])) if neg.any() else 1.0
        best = u
        err = max(abs(f))

        for scale in (1.0, 0.5, 0.25, 0.1, 0.01):
            v = u.copy()
            v[act] += a * scale * du
            v = np.maximum(v, 0)
            v[v < 1e-15] = 0
            e = max(abs(res(v)))
            if e < err:
                best = v
                err = e

        if best is u:
            break

        u = best

    P, Q = M.PQ(MS.z_from_u(M, u, r)[:-1])

    for i in range(m):
        v = dyadic_row(np.r_[P[i], Q[i]])
        P[i] = v[:m]
        Q[i] = v[m:]

    Se, Te = exact_ST(P, Q, r)
    S2 = np.array(Se, float)
    T2 = np.array(Te, float)
    err = float(max(abs(M.order_residuals_ST(S2, T2, np.array([1 / q])))))
    if err > 1e-13:
        raise ValueError(f"order residual {err} at {q}")

    return P, Q, S2, T2, r, err


def convert(src, dst):
    d = json.loads(Path(src).read_text())
    s = d["s"]

    out = {
        k: []
        for k in (
            "q",
            "C",
            "Ceff",
            "C_estimate_B",
            "max_order_residual",
            "P",
            "Q",
            "S",
            "T",
        )
    }

    out.update(
        k=2,
        s=s,
        p=5,
        representation="canonical-binary64-dyadic-v1",
        weight_denominator=DEN,
    )

    for q, S, T, C in zip(d["q"], d["S"], d["T"], d["C"]):
        P, Q, S2, T2, r, e = canonicalize(S, T, C, q)
        for k, v in dict(
            q=q,
            C=r,
            Ceff=r / s,
            C_estimate_B=C,
            max_order_residual=e,
            P=P.tolist(),
            Q=Q.tolist(),
            S=S2.tolist(),
            T=T2.tolist(),
        ).items():
            out[k].append(v)

    Path(dst).write_text(json.dumps(out, indent=1) + "\n")

    return out


def mix(a, b):
    out = {
        k: []
        for k in (
            "q",
            "C",
            "Ceff",
            "C_estimate_B",
            "max_order_residual",
            "P",
            "Q",
            "S",
            "T",
            "s_used",
        )
    }
    out.update(
        k=2, p=5, representation="canonical-binary64-dyadic-v1", weight_denominator=DEN
    )
    assert a["q"] == b["q"]

    for j, q in enumerate(a["q"]):
        x = max((a, b), key=lambda z: z["Ceff"][j])
        for k in out:
            if isinstance(out[k], list):
                out[k].append(x["s"] if k == "s_used" else x[k][j])

    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)

    a, b = [
        convert(
            args.source / f"table_k2_s{s}_p5_fine_pol.json",
            args.destination / f"table_k2_s{s}_p5_fine_pol.json",
        )
        for s in (7, 8)
    ]
    (args.destination / "table_k2_s78_p5_mix.json").write_text(
        json.dumps(mix(a, b), indent=1) + "\n"
    )
