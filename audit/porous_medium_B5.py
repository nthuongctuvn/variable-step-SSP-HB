"""Periodic porous-medium equation with conservative spatial discretization."""

import argparse
import csv
import hashlib
import json
import platform
import time

import numpy as np
import scipy
from scipy.integrate import solve_ivp

from ablation_B4 import ROOT, TAB, ONE, fixed, R

T = 0.1


class PME:
    def __init__(self, n, profile):
        self.n = n
        self.dx = 1 / n
        x = (np.arange(n) + 0.5) * self.dx
        self.u0 = (
            0.02 + np.exp(20 * (np.cos(2 * np.pi * (x - 0.5)) - 1))
            if profile == "smooth"
            else np.maximum(0.0, 1 - ((x - 0.5) / 0.15) ** 2) ** 2
        )
        self.mass = float(self.u0.mean())
        self.M = float(self.u0.max())
        self.mn = float(self.u0.min())
        self.mx = self.M
        self.drift = 0.0
        self.calls = 0
        self.dmin = np.inf
        self.dmax = 0.0
        self.accepted = 0
        self.amn = self.mn
        self.amx = self.M
        self.adrift = 0.0

    def raw(self, t, u):
        v = u * u
        return (np.roll(v, 1) - 2 * v + np.roll(v, -1)) / self.dx**2

    def bound(self, u):
        m = float(np.max(u))
        return float(np.nextafter(self.dx**2 / (4 * m), 0.0)) if m > 0 else np.inf

    def admissible(self, u):
        return bool(np.all(u >= 0.0))

    def Fa(self, u):
        self.calls += 1
        self.mn = min(self.mn, float(u.min()))
        self.mx = max(self.mx, float(u.max()))
        self.drift = max(self.drift, abs(float(u.mean()) - self.mass))
        d = self.bound(u)
        self.dmin = min(self.dmin, d)
        self.dmax = max(self.dmax, d)
        return self.raw(0, u), d

    def monitor(self, u):
        self.accepted += 1
        self.amn = min(self.amn, float(u.min()))
        self.amx = max(self.amx, float(u.max()))
        self.adrift = max(self.adrift, abs(float(u.mean()) - self.mass))

    def jac(self, t, u):
        from scipy.sparse import coo_matrix

        i = np.arange(self.n)
        return coo_matrix(
            (
                np.r_[-4 * u, 2 * u[(i - 1) % self.n], 2 * u[(i + 1) % self.n]]
                / self.dx**2,
                (np.tile(i, 3), np.r_[i, (i - 1) % self.n, (i + 1) % self.n]),
            ),
            shape=(self.n, self.n),
        ).tocsc()


def reference(n, profile):
    p = PME(n, profile)
    a = solve_ivp(p.raw, (0, T), p.u0, method="DOP853", rtol=2.3e-14, atol=3e-16)
    b = solve_ivp(
        p.raw, (0, T), p.u0, method="Radau", rtol=2e-12, atol=2e-14, jac=p.jac
    )
    assert a.success and b.success
    y = a.y[:, -1]
    z = b.y[:, -1]
    return y, dict(
        dop853_nf=a.nfev,
        radau_nf=b.nfev,
        reference_delta_L1=float(np.mean(abs(y - z))),
        reference_delta_Linf=float(np.max(abs(y - z))),
        mass_drift=float(abs(y.mean() - p.mass)),
        initial_min=float(p.u0.min()),
        initial_max=p.M,
        initial_mass=p.mass,
        final_max=float(y.max()),
        initial_D=p.bound(p.u0),
        final_D=p.bound(y),
        FE_growth=p.bound(y) / p.bound(p.u0),
    )


def run(n, profile, sigma, method, ref):
    p = PME(n, profile)
    tr = []
    start = time.process_time()
    if method == "fixed":
        y, s = fixed(p.Fa, p.u0, T, sigma, p.bound(p.u0), p.monitor, tr)
    elif method == "rk":
        y, s = R.run_rk_c(p.Fa, p.u0, T, sigma, monitor=p.monitor)
    elif method == "lmm":
        y, s = R.run_lmm_c(p.Fa, p.u0, T, sigma, sorted(TAB), monitor=p.monitor)
    else:
        y, s = R.run_hb_c(
            p.Fa,
            p.u0,
            T,
            sigma,
            ONE if method == "reactive" or method.startswith("restart") else TAB,
            monitor=p.monitor,
            trace=tr,
            restart_growth=(
                float(method.split("_")[1]) if method.startswith("restart_") else None
            ),
        )

    cpu = time.process_time() - start
    r = {k: v for k, v in s.items() if k != "after_step"}
    hb = [a for a in tr if a["kind"] == "hb"]
    hist = {str(q): sum(a["q"] == q for a in hb) for q in TAB} if tr else None
    err = abs(y - ref)
    nonunit = sum(v for k, v in hist.items() if k != "1.0") if hist else None

    r.update(
        n=n,
        profile=profile,
        sigma=sigma,
        method=method,
        cpu_s=cpu,
        err_L1=float(err.mean()),
        err_Linf=float(err.max()),
        final_min=float(y.min()),
        final_max=float(y.max()),
        mass_error=float(abs(y.mean() - p.mass)),
        evaluated_min=p.mn,
        evaluated_max=p.mx,
        evaluated_mass_drift=p.drift,
        accepted_min=p.amn,
        accepted_max=p.amx,
        accepted_mass_drift=p.adrift,
        FE_growth=p.bound(y) / p.bound(p.u0),
        min_evaluated_FE=p.dmin,
        max_evaluated_FE=p.dmax,
        q_hist=hist,
        nonunit_steps=nonunit,
        nonunit_fraction=nonunit / len(hb) if hb else None,
        mean_input_FE_utilization=(
            float(np.mean([a["h"] / (a["r"] * a["input_D"]) for a in hb]))
            if hb
            else None
        ),
        hmin=min(a["h"] for a in tr) if tr else None,
        hmax=max(a["h"] for a in tr) if tr else None,
        trace=tr,
    )
    assert p.calls == s["nf"] and p.accepted == s["accepted_steps"]
    assert (
        abs(s["t_end"] - T) < 1e-14 and np.all(np.isfinite(y)) and s["violations"] == 0
    )
    assert p.mn >= 0 and p.mx <= p.M + 1e-11 and p.drift < 1e-10
    if tr:
        assert len(tr) == s["accepted_steps"] and sum(hist.values()) == s["steps"]

    return r, y


def plan():
    methods = (
        "fixed",
        "reactive",
        "restart_1.0625",
        "restart_1.125",
        "restart_1.25",
        "vss",
        "rk",
    )
    return (
        [(n, "smooth", 0.9, m) for n in (32, 64, 128) for m in methods]
        + [
            (64, "smooth", s, m)
            for s in (0.25, 0.5, 0.7, 1.0)
            for m in ("vss", "rk", "restart_1.0625")
        ]
        + [(64, "vacuum", 0.9, m) for m in methods]
        + [
            (n, p, 0.9, "lmm")
            for n, p in ((32, "smooth"), (64, "smooth"), (64, "vacuum"))
        ]
        + [(64, "smooth", s, m) for s in (0.125, 0.2, 0.3, 0.4) for m in ("vss", "rk")]
    )  # exploratory follow-up, labelled in report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-lmm", action="store_true")
    ap.add_argument("--only-lmm", action="store_true")
    args = ap.parse_args()
    a = ROOT / "audit"
    path = a / "B5_results.json"
    arrpath = a / "B5_fields.npz"

    env = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        platform=platform.platform(),
        table_sha256=hashlib.sha256(
            (ROOT / "configs/table_k2_s78_p5_mix.json").read_bytes()
        ).hexdigest(),
        controller_sha256=hashlib.sha256(
            (ROOT / "code/cert_runners.py").read_bytes()
        ).hexdigest(),
    )
    out = (
        json.loads(path.read_text())
        if path.exists()
        else dict(environment=env, reference={}, runs={})
    )
    assert out["environment"] == env
    arr = dict(np.load(arrpath, allow_pickle=False)) if arrpath.exists() else {}

    for n, profile, sigma, method in plan():
        if (args.skip_lmm and method == "lmm") or (args.only_lmm and method != "lmm"):
            continue

        tag = f"{profile}_{n}"
        key = f"{tag}_s{sigma}_{method}"
        if key in out["runs"] and "error" not in out["runs"][key]:
            continue
        if tag not in out["reference"]:
            ref, meta = reference(n, profile)
            out["reference"][tag] = meta
            arr["reference_" + tag] = ref
            arr["initial_" + tag] = PME(n, profile).u0
            print("REF", tag, meta, flush=True)

        try:
            r, y = run(n, profile, sigma, method, arr["reference_" + tag])
            out["runs"][key] = r
            arr[key] = y

            print(
                key,
                "RHS",
                r["nf"],
                "err",
                r["err_L1"],
                "restart",
                r["restarts"],
                "q!=1",
                r["nonunit_fraction"],
                "FE growth",
                r["FE_growth"],
                "cpu",
                r["cpu_s"],
                flush=True,
            )
        except Exception as ex:
            out["runs"][key] = dict(
                n=n, profile=profile, sigma=sigma, method=method, error=repr(ex)
            )
            print(key, "ERROR", repr(ex), flush=True)

        path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        np.savez_compressed(arrpath, **arr)

        fields = [
            "profile",
            "n",
            "sigma",
            "method",
            "nf",
            "steps",
            "rk_steps",
            "restarts",
            "startup_steps",
            "terminal_steps",
            "rejected",
            "invalid_rejects",
            "bound_rejects",
            "lp_solves",
            "err_L1",
            "err_Linf",
            "nonunit_fraction",
            "mean_input_FE_utilization",
            "FE_growth",
            "evaluated_min",
            "evaluated_max",
            "evaluated_mass_drift",
            "accepted_mass_drift",
            "mass_error",
            "cpu_s",
            "error",
        ]

        with (a / "B5_results.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(out["runs"].values())


if __name__ == "__main__":
    main()
    assert all(
        "error" not in r
        for r in json.loads((ROOT / "audit/B5_results.json").read_text())[
            "runs"
        ].values()
    )
