"""Generate the 13 main-paper tables and the supplementary numerical tables as CSV.
All numbers are read from newly generated runs, except the frozen coefficient inputs.
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "audit"
O = ROOT / "analysis/tables"
O.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / "b91"), str(ROOT / "code")]

from poly import coefficients, SPECS
from hbssp import ssp_coefficient, lmm_stage


def read(p):
    return json.loads(Path(p).read_text())


def write(n, rows):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    assert len(df), n
    df.to_csv(O / (n + ".csv"), index=False, na_rep="")
    print(n, len(df), flush=True)


# Table 1: authoritative coefficient tables, not numerical search estimates.
a, b, m = [
    read(ROOT / "configs" / f"table_k2_s{s}_p5_{tail}.json")
    for s, tail in [(7, "fine_pol"), (8, "fine_pol"), (78, "mix")]
]
assert a["q"] == b["q"] == m["q"]

write(
    "Table_01",
    pd.DataFrame(
        dict(
            q=a["q"],
            C7=a["C"],
            Ceff7=a["Ceff"],
            C8=b["C"],
            Ceff8=b["Ceff"],
            mixed=m["s_used"],
        )
    ),
)

abl = read(A / "ablation_B4.json")["cases"]
sens = read(A / "restart_sensitivity_B4.json")

# Table 2: group accepted HB ratios, excluding RK startup and fallback steps.
cases = [
    ("sod400", 0.9),
    ("shu400", 0.9),
    ("r123_200", 0.9),
    ("leblanc800", 0.9),
    ("sedov201", 0.9),
    ("jump_up200", 1.0),
    ("jump_down200", 1.0),
]

rows = []
for name, sigma in cases:
    r = abl[f"{name}_s{sigma}"]["methods"]["vss"]
    h = {float(k): v for k, v in r["q_hist"].items()}

    row = dict(
        case=name,
        sigma=sigma,
        steps=r["steps"],
        q_le_075=sum(v for q, v in h.items() if q <= 0.75),
        q0875=h.get(0.875, 0),
        q09375=h.get(0.9375, 0),
        q1=h.get(1.0, 0),
        q10625=h.get(1.0625, 0),
        q1125_to_15=sum(v for q, v in h.items() if 1.125 <= q <= 1.5),
        q_ge_175=sum(v for q, v in h.items() if q >= 1.75),
    )
    assert row["steps"] == sum(list(row.values())[3:])
    rows.append(row)

write("Table_02", rows)

# Index hyperbolic benchmark records.
rec = [read(p) for p in (A / "B6_runs").glob("*.json")]
assert len(rec) == 64 and all("failure" not in r for r in rec)
D = {(r["case"], r["N"], r["sigma"], r["method"]): r for r in rec}
assert len(D) == 64
M = ["rk", "hb", "lmm"]
sg = (0.8, 0.85, 0.9, 0.95, 0.98, 1.0)

write(
    "Table_03",
    [
        dict(case=c, method=k, **{f"sigma_{s:g}": D[c, n, s, k]["nf"] for s in sg})
        for c, n, methods in [("sod", 400, M), ("leblanc", 800, M[:2])]
        for k in methods
    ],
)

r = pd.read_csv(ROOT / "b93/results/summary.csv")
r = r[r.sigma == 1.0]

rows = []
for eta in (1.0, 0.99, 0.95, 0.9):
    row = {"eta": eta}
    for c in ("sod", "leblanc"):
        q = r[(r.case == c) & (r.eta == eta)]
        assert len(q) == 1
        row.update({f"{c}_rhs": q.nf.iloc[0], f"{c}_rejected": q.rejected.iloc[0]})
    rows.append(row)

write("Table_04", rows)

cv = read(A / "convergence_B3.json")["cases"]
e = {
    (c["problem"], c["mesh"], r["N"]): r
    for c in cv
    if c["method"] == "Mixed" and c["startup"] == "exact"
    for r in c["rows"]
}

rows = []
for n in (32, 64, 128, 256, 512, 1024):
    row = {"N": n}
    for p in ("pendulum", "quadratic_decay"):
        for mesh in ("alternating", "all_ratios"):
            row[p + "_" + mesh] = e[p, mesh, n]["max_error"]
    row.update(
        hmax=e["quadratic_decay", "all_ratios", n]["hmax"],
        rate=e["quadratic_decay", "all_ratios", n]["rate_max"],
    )
    rows.append(row)

write("Table_05", rows)

rows = []
for n, sigmas in [
    ("burgers200", [0.9, 1.0]),
    ("smooth50", [0.9]),
    ("smooth100", [0.9]),
    ("smooth200", [0.9]),
    ("jump_up200", [0.9, 1.0]),
    ("jump_down200", [0.9, 1.0]),
    ("sod400", [0.9]),
    ("shu400", [0.9]),
]:
    for sigma in sigmas:
        d = abl[f"{n}_s{sigma}"]["methods"]
        v = d["vss"]
        rs = d["restart"]

        rows.append(
            dict(
                case=n,
                sigma=sigma,
                **{k: d[k]["nf"] for k in ["fixed", "reactive", "restart", "vss"]},
                nonunit_pct=100 * v["nonunit_fraction"],
                error_ratio=v["err_L1"] / rs["err_L1"],
            )
        )

write("Table_06", rows)

write(
    "Table_07",
    [
        dict(
            case=c,
            **{
                f"{k}_{field}": D[c, 200, 1.0, k][field]
                for k in M
                for field in ("nf", "restarts", "rejected")
            },
        )
        for c in ("jump_up", "jump_down")
    ],
)

write(
    "Table_08",
    [
        dict(
            case=c,
            N=n,
            **{
                f"{k}_{field}": D[c, n, 0.9, k][field]
                for field in ("nf", "error_mean")
                for k in M
            },
        )
        for c, n in [
            ("smooth", 50),
            ("smooth", 100),
            ("smooth", 200),
            ("smooth", 400),
            ("sod", 400),
            ("shu_osher", 400),
            ("vortex", 40),
            ("riemann", 60),
        ]
    ],
)

write(
    "Table_09",
    [
        dict(
            case=c,
            N=n,
            **{k + "_nf": D[c, n, 0.9, k]["nf"] for k in M},
            min_rho_hb=D[c, n, 0.9, "hb"]["min_rho"],
            min_p_hb=D[c, n, 0.9, "hb"]["min_p"],
        )
        for c, n in [("r123", 200), ("leblanc", 800), ("sedov", 201)]
    ],
)

pme = read(A / "B5_results.json")

rows = []
for n, profile in [(32, "smooth"), (64, "smooth"), (128, "smooth"), (64, "vacuum")]:
    tag = f"{profile}_{n}"
    base = f"{tag}_s0.9_"
    d = pme["runs"]
    v = d[base + "vss"]
    best = min(
        d[base + k]["nf"] for k in ("restart_1.0625", "restart_1.125", "restart_1.25")
    )

    rows.append(
        dict(
            profile=profile,
            N=n,
            fixed=d[base + "fixed"]["nf"],
            restart_best=best,
            vss=v["nf"],
            rk=d[base + "rk"]["nf"],
            lmm=d.get(base + "lmm", {}).get("nf"),
            nonunit_pct=100 * v["nonunit_fraction"],
            FE_growth=pme["reference"][tag]["FE_growth"],
        )
    )

write("Table_10", rows)

F = pd.read_csv(ROOT / "B91_results/full/summary.csv")
assert len(F) == 230

methods = ["rk", "hb", "lmm", "poly85", "poly105"]
f = (
    F[F.sigma == 0.9]
    .pivot(index=["case", "N"], columns="method", values="nf")
    .reset_index()
)
write("Table_11", f[["case", "N"] + methods])

T = pd.read_csv(ROOT / "B91_final_results/timing/matched_thresholds.csv")
assert len(T) == 15 and T[T.eligible].threshold_verified.all()

write(
    "Table_12",
    T.pivot(index="target", columns="method", values="cpu_median_s")
    .reindex(columns=methods)
    .sort_index(ascending=False)
    .reset_index(),
)

r = pd.read_csv(ROOT / "b94/ablation.csv")
assert len(r) == 52

cols = ["Q3", "Q5", "Q7", "Q12"]
out = []

for (c, sg), g in r.groupby(["case", "sigma"]):
    d = {x.table: x for _, x in g.iterrows()}
    assert len(d) == 4
    out.append(
        dict(
            case=c,
            sigma=sg,
            **{f"{q}_{key}": d[q][key] for q in cols for key in ("rhs", "restart")},
        )
    )

write("Table_13", out)

# Tables S1–S3 use the canonical audit, LP bounds and multistart results.
ca = read(A / "canonical_audit.json")

rows = []
for s, tail, bound in [
    (7, "fine_pol", 0.386),
    (8, "fine_pol", 0.355),
    (78, "mix", 0.368),
]:
    rr = ca[f"table_k2_s{s}_p5_{tail}.json"]
    assert len(rr) == 12

    rows.append(
        dict(
            method="Mixed" if s == 78 else f"HB{s}",
            max_abs_T=max(r["beta"] for r in rr),
            beta_bound=bound,
            min_theta=min(r["theta"] for r in rr),
            max_theta=max(r["theta"] for r in rr),
            max_order_residual=max(r["order_residual"] for r in rr),
        )
    )

write("Table_S1", rows)

write("Table_S2", pd.read_csv(ROOT / "b94/multistart.csv"))

rows = []
for k in (8, 10):
    aa, bb, c = coefficients(k, 1, [1] * (k - 1), True)
    for i, a0, b0 in zip(SPECS[k][0], aa, bb):
        rows.append(
            dict(
                method=f"POLY{k}5",
                i=i + 1,
                alpha=float(a0),
                beta=float(b0),
                Ceff=float(c),
            )
        )

write("Table_S3", rows)

# Other supplementary data, in presentation order.

d = pd.read_csv(ROOT / "analysis/advection_verified.csv")

write(
    "Table_S4",
    d[d.sigma == 0.9][
        [
            "N",
            "method",
            "nf",
            "recomputed_total",
            "recomputed_time",
            "time_error_resolved",
        ]
    ],
)

d = pd.read_csv(ROOT / "analysis/advection_thresholds.csv")
write("Table_S5", d[d.N == 100])
write("Table_S6", d[d.N == 400])

write("Table_S7", pd.read_csv(ROOT / "b94/advection_temporal.csv"))

# Full restart thresholds and safety-factor sweep, for paragraph-level statements.

rows = []
for case, d in sens.items():
    old = abl[case]["methods"]
    rows.append(
        dict(
            case=case,
            restart_1_0625=old["restart"]["nf"],
            restart_1_125=d["1.125"]["nf"],
            restart_1_25=d["1.25"]["nf"],
            vss=old["vss"]["nf"],
        )
    )

write("restart_thresholds", rows)
print("All 13 main tables and 7 supplementary tables generated.", flush=True)
