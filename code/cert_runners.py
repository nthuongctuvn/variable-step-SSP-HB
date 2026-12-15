"""Guarded time integrators. HB uses authoritative canonical Shu--Osher weights.
SSP checks precede every forward Euler contribution; invalid stages are never
passed to an RHS if a domain predicate is provided. +inf is a valid FE limit;
NaN, nonpositive limits, and nonfinite RHS are failures. certify=False is only
for empirical threshold experiments, not an SSP certificate.
"""

import numpy as np

import hbssp as H

C_RK = 6.0
MAX_RETRIES = 64
MAX_ACCEPTED_STEPS = 1_000_000


class InvalidStage(Exception):
    pass


class StepBound(Exception):
    def __init__(self, d):
        self.d = d


def _valid(y, check):
    if not np.all(np.isfinite(y)) or (check is not None and not check(y)):
        raise InvalidStage("nonfinite or inadmissible state")


def _bound(d):
    d = float(d)
    if np.isnan(d) or d <= 0:
        raise InvalidStage("invalid FE limit")
    return d


def _check_for(Fa, admissible):
    if admissible is not None:
        return admissible
    return getattr(Fa, "admissible", None) or getattr(
        getattr(Fa, "__self__", None), "admissible", None
    )


def _eval(Fa, y, st, check):
    _valid(y, check)
    st["nf"] += 1

    try:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            f, d = Fa(y)
    except (FloatingPointError, OverflowError, ZeroDivisionError) as ex:
        raise InvalidStage(str(ex)) from ex

    f = np.asarray(f)
    if f.shape != y.shape or not np.all(np.isfinite(f)):
        raise InvalidStage("invalid RHS")

    return f, _bound(d)


def _within(h, r, d):
    dt = h / r
    if dt != d:
        return dt < d
    if np.isposinf(d):
        return True
    hn, hd = float(h).as_integer_ratio()
    rn, rd = float(r).as_integer_ratio()
    dn, dd = float(d).as_integer_ratio()
    return hn * rd * dd <= dn * rn * hd


def _fe(y, f, d, h, r, st, certify, check):
    # Strict comparison of the actual binary64 FE substep; no positive tolerance.
    dt = h / r
    if not _within(h, r, d):
        if certify:
            raise StepBound(d)
        st["violations"] += 1
    v = y + dt * f
    _valid(v, check)
    return v


def _params(T, sigma, certify):
    if (
        not np.isfinite(T)
        or T < 0
        or not np.isfinite(sigma)
        or sigma <= 0
        or (certify and sigma > 1)
    ):
        raise ValueError("invalid T or sigma")


def _stats(monitor):
    return dict(
        nf=0,
        steps=0,
        rejected=0,
        restarts=0,
        violations=0,
        invalid_rejects=0,
        bound_rejects=0,
        startup_steps=0,
        terminal_steps=0,
        rk_steps=0,
        accepted_steps=0,
        t_end=0.0,
        after_step=monitor or (lambda y: None),
    )


def _reject(st, ex):
    st["rejected"] += 1
    st["bound_rejects" if isinstance(ex, StepBound) else "invalid_rejects"] += 1


def _advance(t, h, T, st, y):
    if st["accepted_steps"] >= MAX_ACCEPTED_STEPS:
        raise RuntimeError("accepted step budget exhausted")
    new = t + h
    if new <= t or new > T:
        raise RuntimeError("time step cannot advance within endpoint")
    st["accepted_steps"] += 1
    st["t_end"] = new
    st["after_step"](y)
    return new


def rk_step_c(
    Fa, y, fy, dy, hmax, sigma, st, cap=np.inf, certify=True, admissible=None
):
    check = _check_for(Fa, admissible)
    dy = _bound(dy)
    D = dy
    limit = min(hmax, cap)

    for _ in range(MAX_RETRIES):
        h = min(limit, sigma * C_RK * D)
        if certify and not _within(h, C_RK, D):
            h = np.nextafter(h, 0.0)
        if not np.isfinite(h) or h <= 0:
            raise RuntimeError("nonpositive or nonfinite RK step")

        try:
            v = y
            f = fy
            d = dy

            for i in range(5):
                if i:
                    f, d = _eval(Fa, v, st, check)
                v = _fe(v, f, d, h, C_RK, st, certify, check)

            a = v

            # Algebraically equivalent convex form; avoids subtractive cancellation.
            v = 0.6 * y + 0.4 * a
            for _ in range(4):
                f, d = _eval(Fa, v, st, check)
                v = _fe(v, f, d, h, C_RK, st, certify, check)

            f, d = _eval(Fa, v, st, check)
            v = _fe(v, f, d, h, C_RK, st, certify, check)
            ynew = 0.04 * y + 0.36 * a + 0.6 * v
            fn, dn = _eval(Fa, ynew, st, check)
            st["rk_steps"] += 1

            return ynew, h, fn, dn
        except (StepBound, InvalidStage) as ex:
            _reject(st, ex)
            if isinstance(ex, StepBound):
                D = min(D, ex.d)
                limit = min(limit, np.nextafter(h, 0.0))
            else:
                limit = min(limit, 0.5 * h)

    raise RuntimeError("RK retry limit reached")


def run_rk_c(Fa, y0, T, sigma, monitor=None, certify=True, admissible=None):
    _params(T, sigma, certify)
    st = _stats(monitor)
    check = _check_for(Fa, admissible)
    y = np.asarray(y0, float)
    t = 0.0
    f, d = _eval(Fa, y, st, check)

    while t < T:
        y, h, f, d = rk_step_c(
            Fa, y, f, d, T - t, sigma, st, certify=certify, admissible=check
        )
        t = _advance(t, h, T, st, y)
        st["steps"] += 1

    return y, st


def _qstar(tab, hprev, sigma, D):
    qs = np.array(sorted(tab))
    Cs = np.array([tab[q][2] for q in qs])
    grid = np.linspace(qs[0], qs[-1], 2001)
    ok = grid[sigma * np.interp(grid, qs, Cs) * D >= grid * hprev]
    return float(ok.max()) if ok.size else None


def hb_trial(Fa, yp, yc, fp, fc, dp, dc, h, entry, st, certify, check):
    P, Q, r = entry
    w = [yp, yc]
    fs = [fp, fc]
    ds = [dp, dc]
    fe = {}

    for i in range(2, len(P)):
        v = Q[i, 0] * yp + Q[i, 1] * yc
        for j in np.flatnonzero(P[i]):
            if j not in fe:
                fe[j] = _fe(w[j], fs[j], ds[j], h, r, st, certify, check)
            v = v + P[i, j] * fe[j]
        _valid(v, check)
        w.append(v)
        f, d = _eval(Fa, v, st, check)
        fs.append(f)
        ds.append(d)

    return w[-1], fs[-1], ds[-1]


def _hb_cap(sigma, r, D, certify):
    cap = sigma * r * D

    # At sigma=1 a rounded-up product can fail the exact comparison at the next HB step.
    if certify and np.isfinite(cap) and not _within(cap, r, D):
        cap = np.nextafter(cap, 0.0)
    return cap


def run_hb_c(
    Fa,
    y0,
    T,
    sigma,
    tab,
    monitor=None,
    certify=True,
    fixed_h=None,
    record_gap=False,
    admissible=None,
    trace=None,
    restart_growth=None,
):
    _params(T, sigma, certify)
    st = _stats(monitor)
    check = _check_for(Fa, admissible)
    canon = getattr(tab, "canonical", {})
    if set(canon) != set(tab):
        raise ValueError("HB requires canonical coefficient tables")
    if fixed_h is not None and (not np.isfinite(fixed_h) or fixed_h <= 0):
        raise ValueError("invalid fixed_h")

    QS = sorted(tab, reverse=True)
    C1 = tab[1.0][2]
    yp = np.asarray(y0, float)
    fp, dp = _eval(Fa, yp, st, check)
    used = []
    t = 0.0
    if T == 0:
        st["q_hist"] = {str(q): 0 for q in sorted(tab)}
        return yp, st

    cap0 = fixed_h if fixed_h is not None else _hb_cap(sigma, C1, dp, certify)
    yc, hprev, fc, dc = rk_step_c(
        Fa, yp, fp, dp, T, sigma, st, cap=cap0, certify=certify, admissible=check
    )
    t = _advance(t, hprev, T, st, yc)
    st["startup_steps"] += 1
    if trace is not None:
        trace.append(dict(kind="startup", h=hprev, t=t, q=None, input_D=dp, r=C_RK))

    while t < T:
        D = min(dp, dc)
        initial_D = D
        accepted = False
        remaining = T - t

        # Try each ratio at most once, and smaller feasible ratios before RK fallback.
        grow = (
            restart_growth is not None
            and fixed_h is None
            and min(remaining, _hb_cap(sigma, C1, D, certify)) >= restart_growth * hprev
        )

        for q in [] if grow else QS:
            if fixed_h is not None and (
                q != 1.0 or abs(hprev - fixed_h) > 1e-12 * fixed_h
            ):
                continue

            h = q * hprev
            C = tab[q][2]
            if (
                h > remaining
                or t + h <= t
                or (fixed_h is None and h > sigma * C * D)
                or (certify and not _within(h, C, D))
            ):
                continue

            try:
                ynew, fn, dn = hb_trial(
                    Fa, yp, yc, fp, fc, dp, dc, h, canon[q], st, certify, check
                )
            except (StepBound, InvalidStage) as ex:
                _reject(st, ex)
                if isinstance(ex, StepBound):
                    D = min(D, ex.d)
                continue

            accepted = True
            if record_gap:
                qs = _qstar(tab, hprev, sigma, D)
                if qs is not None:
                    st.setdefault("gap", []).append((q, qs))

            used.append(q)
            st["steps"] += 1
            break

        if not accepted:
            terminal = remaining < min(QS) * hprev
            cap = fixed_h if fixed_h is not None else _hb_cap(sigma, C1, D, certify)

            ynew, h, fn, dn = rk_step_c(
                Fa,
                yc,
                fc,
                dc,
                remaining,
                sigma,
                st,
                cap=cap,
                certify=certify,
                admissible=check,
            )
            if terminal:
                st["terminal_steps"] += 1
            else:
                st["restarts"] += 1

        yp, fp, dp, yc, fc, dc = yc, fc, dc, ynew, fn, dn
        t = _advance(t, h, T, st, yc)
        hprev = h
        if trace is not None:
            trace.append(
                dict(
                    kind="hb" if accepted else ("terminal" if terminal else "restart"),
                    h=h,
                    t=t,
                    q=q if accepted else None,
                    input_D=initial_D,
                    r=C if accepted else C_RK,
                )
            )

    st["q_hist"] = {str(q): used.count(q) for q in sorted(tab)}

    return yc, st


# LMM comparator: original LP formulation, guarded RK startup and endpoint.
def run_lmm_c(
    Fa, y0, T, sigma, QS, k=10, p=5, monitor=None, certify=True, admissible=None
):
    _params(T, sigma, certify)
    check = _check_for(Fa, admissible)
    st = _stats(monitor)
    lmm = H.lmm_stage()
    C1, _ = H.ssp_coefficient(lmm, k, p, r_hi=1.0)
    y0 = np.asarray(y0, float)
    f0, d0 = _eval(Fa, y0, st, check)
    ys, fs, ds, hs = [y0], [f0], [d0], []
    t = 0.0
    eps_t = 0.0

    for _ in range(k - 1):  # starting values: certified RK, capped
        if t >= T:
            break

        y, h, f, d = rk_step_c(
            Fa,
            ys[-1],
            fs[-1],
            ds[-1],
            T - t,
            sigma,
            st,
            cap=sigma * C1 * min(ds),
            certify=certify,
            admissible=check,
        )
        ys.append(y)
        fs.append(f)
        ds.append(d)
        hs.append(h)
        t = _advance(t, h, T, st, y)
        st["startup_steps"] += 1

    nlp = 0

    while T - t > eps_t:
        chosen = None
        D = min(ds[-k:])

        for qq in sorted(QS, reverse=True):
            h = qq * hs[-1]
            if h > T - t or t + h <= t:
                continue
            rho = [hs[-i] / h for i in range(1, k)]
            r_need = h / (sigma * D) if np.isfinite(D) else 1e-12
            ok, x = H.feasible(lmm, k, p, rho, r_need, return_x=True)
            nlp += 1
            if ok:
                chosen = (h, x)
                break

        if chosen is None:
            y, h, f, d = rk_step_c(
                Fa,
                ys[-1],
                fs[-1],
                ds[-1],
                T - t,
                sigma,
                st,
                cap=sigma * C1 * D,
                certify=certify,
                admissible=check,
            )
            if t + min(QS) * hs[-1] <= T:
                st["restarts"] += 1
            ys.append(y)
            fs.append(f)
            ds.append(d)
            hs.append(h)
            t = _advance(t, h, T, st, y)
        else:
            h, x = chosen
            c = H.unpack(x, k, 1)
            ynew = c["d0"] * ys[-1] + h * c["b"][0] * fs[-1]
            for j in range(k - 1):
                ynew = ynew + c["d"][j] * ys[-2 - j] + h * c["e"][j] * fs[-2 - j]
            f, d = _eval(Fa, ynew, st, check)
            ys.append(ynew)
            fs.append(f)
            ds.append(d)
            hs.append(h)
            t = _advance(t, h, T, st, ynew)
            st["steps"] += 1

        ys, fs, ds, hs = ys[-k:], fs[-k:], ds[-k:], hs[-k:]

    st["lp_solves"] = nlp

    return ys[-1], st
