"""Polynomial extensions following Mohammadi et al. (2019), Procedure 3.
POLY85 uses printed tau; POLY105 uses fixed-step LP support and shared
slack parameter approximated by a rational; not a published MODES method.
"""

import numpy as np

from fractions import Fraction

SPECS = {
    8: ((0, 3, 4, 7), Fraction(2433, 353)),
    10: ((0, 4, 5, 9), Fraction(354377, 100000)),
}


# tau10 is a decimal rational approximation to 1/C from the fixed-step LP.
def coefficients(k, h, past, exact=False):
    ids, tau = SPECS[k]
    if len(past) != k - 1 or h <= 0 or any(v <= 0 for v in past):
        raise ValueError("invalid history")
    if exact:
        import sympy as sp

        cv = lambda v: (
            sp.Rational(v.numerator, v.denominator)
            if isinstance(v, Fraction)
            else sp.Rational(str(v))
        )
        past = [cv(v) / cv(h) for v in past]
        tau = cv(tau)
    else:
        past = np.asarray(past, float) / h
        tau = float(tau)

    x = [0]
    for v in past:
        x.append(x[-1] - v)

    # Scale polynomial basis by oldest node magnitude to improve conditioning.
    scale = max(sp.S.One if exact else 1.0, -x[-1])
    z = [v / scale for v in x]

    def v(z):
        return [1] + [z**j for j in range(1, 6)]

    def d(z):
        return [0] + [j * z ** (j - 1) / scale for j in range(1, 6)]

    a, b = ids[1:3]

    A = [
        v(z[0]),
        d(z[0]),
        [u + tau * past[a - 1] * w for u, w in zip(v(z[a]), d(z[a]))],
        [u + tau * past[b - 1] * w for u, w in zip(v(z[b]), d(z[b]))],
        v(z[-1]),
        d(z[-1]),
    ]
    if exact:
        w = sp.Matrix(A).T.inv() * sp.Matrix(v(1 / scale))
        al = [w[i] for i in (0, 2, 3, 4)]
        be = [w[1], tau * past[a - 1] * w[2], tau * past[b - 1] * w[3], w[5]]
        assert all(
            sp.simplify(
                sum(
                    aa * x[i] ** j + bb * (j * x[i] ** (j - 1) if j else 0)
                    for i, aa, bb in zip(ids, al, be)
                )
                - 1
            )
            == 0
            for j in range(6)
        )

        return (
            al,
            be,
            (
                min(aa / bb for aa, bb in zip(al, be) if bb > 0)
                if min(al + be) >= 0
                else 0
            ),
        )

    mat = np.asarray(A, float).T
    target = np.asarray(v(1 / scale), float)
    w = np.linalg.solve(mat, target)
    al = w[[0, 2, 3, 4]]
    be = np.array([w[1], tau * past[a - 1] * w[2], tau * past[b - 1] * w[3], w[5]])

    # Reject rather than clip negative weights or ill-conditioned solutions.
    if (
        not np.all(np.isfinite(w))
        or np.min(al) <= 0
        or np.min(be) < 0
        or abs(al.sum() - 1) > 1e-11
        or np.max(abs(mat @ w - target)) > 1e-11
    ):
        return al, be, 0.0

    return al, be, float(np.min(al[be > 0] / be[be > 0])) if np.any(be > 0) else 0.0


def run(
    Fa, y0, T, sigma, k, monitor=None, admissible=None, policy="smooth", growth=1.02
):
    if policy not in ("smooth", "greedy") or not 1 <= growth <= 1.25:
        raise ValueError("unknown policy/growth")

    import cert_runners as R

    import time

    R._params(T, sigma, True)
    st = R._stats(monitor)
    check = R._check_for(Fa, admissible)
    ids, tau = SPECS[k]
    tic = time.process_time()
    C1 = coefficients(k, 1, [1] * (k - 1))[2]
    initial_coefficient_cpu = time.process_time() - tic
    y = np.asarray(y0, float)
    f, d = R._eval(Fa, y, st, check)
    ys, fs, ds, hs = [y], [f], [d], []
    t = 0.0
    startcap = None

    st.update(
        coefficient_solves=1,
        coefficient_cpu_s=initial_coefficient_cpu,
        infeasible_trials=0,
        history_resets=0,
        history_vectors_max=1,
        poly_steps=0,
        terminal_steps=0,
        policy=policy,
        growth_limit=growth if policy == "smooth" else 1.25,
        ratio_min=None,
        ratio_max=None,
        max_fe_utilization=0.0,
    )

    while t < T:
        rem = T - t
        D = min(ds)
        chosen = None
        if len(ys) == k:
            past = hs[::-1]
            prev = hs[-1]

            # Search continuously valued h; no HB ratio table. Explore both sides
            # of previous step because positivity need not be monotonic in h.
            upper = (
                min(rem, growth * prev, 0.995 * sigma * min(C1, 1 / float(tau)) * d)
                if policy == "smooth"
                else min(rem, 1.25 * prev, sigma * D)
            )

            def trial(h):
                if not np.isfinite(h) or h <= 0 or h > rem or t + h <= t:
                    return None

                tic = time.process_time()
                st["coefficient_solves"] += 1

                try:
                    a, b, c = coefficients(k, h, past)
                except (ValueError, np.linalg.LinAlgError, OverflowError):
                    st["infeasible_trials"] += 1
                    return None
                finally:
                    st["coefficient_cpu_s"] += time.process_time() - tic

                if (
                    c <= 0
                    or (policy == "greedy" and h > sigma * c * D * (1 - 1e-12))
                    or any(
                        (h * bb / aa > (1 - 1e-12) * sigma * ds[-1 - i])
                        or not R._within(h, float(aa / bb), ds[-1 - i])
                        for i, aa, bb in zip(ids, a, b)
                        if bb > 0
                    )
                ):
                    st["infeasible_trials"] += 1
                    return None

                return h, a, b, c

            # Try likely cap, then search descending near previous step, then
            # refine a local feasible/infeasible bracket. Not a global optimum.
            top = upper
            low = None
            high = None

            for h in sorted(
                set(
                    [top]
                    + [
                        min(top, prev * q)
                        for q in (
                            1.125,
                            1.0625,
                            1.02,
                            1.01,
                            1.005,
                            1.0,
                            0.995,
                            0.99,
                            0.98,
                            0.97,
                            0.95,
                            0.9,
                            0.8,
                            0.65,
                            0.5,
                            0.25,
                            0.1,
                        )
                    ]
                ),
                reverse=True,
            ):
                cand = trial(h)
                if cand is not None:
                    low = cand
                    break
                high = h

            if low is not None:
                if high is not None and high > low[0]:
                    for _ in range(5):
                        mid = (high + low[0]) / 2
                        cand = trial(mid)
                        if cand is None:
                            high = mid
                        else:
                            low = cand
                chosen = low
            if chosen is not None:
                h, a, b, c = chosen
                try:
                    v = np.zeros_like(y)
                    for i, aa, bb in zip(ids, a, b):
                        z = ys[-1 - i] + (h * bb / aa) * fs[-1 - i]
                        R._valid(z, check)
                        v += aa * z
                    fn, dn = R._eval(Fa, v, st, check)
                except R.InvalidStage as ex:
                    R._reject(st, ex)
                    chosen = None
                else:
                    ratio = h / prev
                    st["ratio_min"] = (
                        ratio
                        if st["ratio_min"] is None
                        else min(ratio, st["ratio_min"])
                    )
                    st["ratio_max"] = (
                        ratio
                        if st["ratio_max"] is None
                        else max(ratio, st["ratio_max"])
                    )
                    st["max_fe_utilization"] = max(
                        st["max_fe_utilization"],
                        max((h * bb / aa) / ds[-1 - i] for i, aa, bb in zip(ids, a, b)),
                    )
                    y, f, d = v, fn, dn
                    st["steps"] += 1
                    st["poly_steps"] += 1
        if chosen is None:
            if len(ys) == k:
                # Finish with a single guarded RK step if endpoint is feasible;
                # otherwise clear history and rebuild k-1 near-uniform steps.
                if rem <= sigma * R.C_RK * d:
                    y, h, f, d = R.rk_step_c(
                        Fa, y, f, d, rem, sigma, st, admissible=check
                    )
                    st["terminal_steps"] += 1
                    if h < rem:
                        ys, fs, ds, hs = [ys[-1]], [fs[-1]], [ds[-1]], []
                        startcap = h
                        st["history_resets"] += 1
                        st["restarts"] += 1
                else:
                    ys, fs, ds, hs = [y], [f], [d], []
                    startcap = None
                    st["history_resets"] += 1
                    st["restarts"] += 1

                    D = d
                    startcap = 0.9 * sigma * C1 * D

                    y, h, f, d = R.rk_step_c(
                        Fa,
                        y,
                        f,
                        d,
                        rem,
                        sigma,
                        st,
                        cap=min(startcap, 0.995 * sigma * min(C1, 1 / float(tau)) * d),
                        admissible=check,
                    )
                    startcap = h
                    st["startup_steps"] += 1
            else:
                if startcap is None:
                    startcap = 0.9 * sigma * C1 * D
                y, h, f, d = R.rk_step_c(
                    Fa,
                    y,
                    f,
                    d,
                    rem,
                    sigma,
                    st,
                    cap=min(startcap, 0.995 * sigma * min(C1, 1 / float(tau)) * d),
                    admissible=check,
                )
                startcap = h
                st["startup_steps"] += 1

        t = R._advance(t, h, T, st, y)
        ys.append(y)
        fs.append(f)
        ds.append(d)
        hs.append(h)
        ys, fs, ds, hs = ys[-k:], fs[-k:], ds[-k:], hs[-(k - 1) :]
        st["history_vectors_max"] = max(st["history_vectors_max"], len(ys))

    return y, st
