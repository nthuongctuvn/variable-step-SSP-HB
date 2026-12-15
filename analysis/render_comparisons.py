"""Generate comparison tables and vector figures."""

from pathlib import Path
import json
import csv
import re
import math
import sys
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
audit_dir = ROOT / "audit"
analysis_dir = ROOT / "analysis"
(analysis_dir / "figures").mkdir(exist_ok=True)

files = sorted((audit_dir / "B6_runs").glob("*.json"))
records = [json.loads(p.read_text()) for p in files]
data = {
    (r["case"], r["N"], r["sigma"], r["method"]): r
    for r in records
    if "failure" not in r
}
assert len(data) == len(records), [r for r in records if "failure" in r]

methods = ("rk", "hb", "lmm")
label = {"rk": "SSPRK(10,4)", "hb": "HB-VSS", "lmm": "LMM-VSS"}


def get(c, n, g, m):
    return data.get((c, n, g, m))


def count(r):
    return str(r["nf"]) if r else "--"


def exp(x):
    if x is None:
        return "--"
    a, b = f"{x:.3e}".split("e")
    return "$" + a + r"\times10^{" + str(int(b)) + "}$"


def table(caption, tag, cols, head, rows):
    return (
        "\\begin{table}[t]\n\\caption{"
        + caption
        + "}\\label{"
        + tag
        + "}\n\\centering\\small\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{"
        + cols
        + "}\n\\toprule\n"
        + head
        + r" \\"
        + "\n\\midrule\n"
        + "\n".join(" & ".join(row) + r" \\" for row in rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )


safety_factors = (0.8, 0.85, 0.9, 0.95, 0.98, 1.0)

rows = []
for c, n, case_label in [("sod", 400, "Sod"), ("leblanc", 800, "Leblanc")]:
    for m in methods:
        results = [get(c, n, g, m) for g in safety_factors]
        if not all(results) and c == "leblanc":
            continue
        if not all(results):
            raise RuntimeError("missing " + str((c, m)))
        v = [r["nf"] for r in results]
        rows.append(
            [case_label + ", " + label[m]]
            + [r"\textbf{" + str(a) + "}" if a == min(v) else str(a) for a in v]
        )

sigma = table(
    "RHS evaluations for the sampled safety factors; best observed count in "
    "each row is in bold. The full three-method sweep is on Sod; the "
    "Leblanc sweep compares HB and RK.",
    "tab:sigma",
    "lrrrrrr",
    r"Method & $0.8$ & $0.85$ & $0.9$ & $0.95$ & $0.98$ & $1$",
    rows,
)

sod_runs = [get("sod", 400, g, m) for g in safety_factors for m in methods]
best = {m: min(r["nf"] for r in sod_runs if r["method"] == m) for m in methods}
sigma += (
    f'On Sod the best sampled counts are {best["rk"]}, {best["hb"]} '
    f'and {best["lmm"]} for RK, HB and LMM, respectively. '
    f'At $\\sigma=1$ RK uses {get("sod", 400, 1.0, "rk")["nf"]} evaluations '
    f'and {get("sod", 400, 1.0, "rk")["rejected"]} rejected trials; '
    "early rejection can require further retries before a feasible step "
    "is found. The sweep does not optimize all controller parameters.\n"
)

rows = []
for c, case_label in [
    ("jump_up", r"$\dtfe$ increases"),
    ("jump_down", r"$\dtfe$ decreases"),
]:
    results = [get(c, 200, 1.0, m) for m in methods]
    assert all(results)
    assert all(r["tvmax"] <= 2 + 2e-10 for r in results), results
    rows.append(
        [case_label]
        + [f'{r["nf"]} ({r["restarts"]}, {r["rejected"]})' for r in results]
    )

jump = table(
    "Eightfold change of FE limit at $t=1$, $\\sigma=1$: RHS evaluations "
    "(reported nonterminal restarts, rejected trials). Output TV remains at "
    "or below its initial value within numerical tolerance. LMM feasibility "
    "is numerical.",
    "tab:jump",
    "lrrr",
    r"Change & RK & HB-VSS & LMM-VSS",
    rows,
)

rows = []
for c, n, case_label in [
    ("smooth", 50, "Advection (50)"),
    ("smooth", 100, "Advection (100)"),
    ("smooth", 200, "Advection (200)"),
    ("smooth", 400, "Advection (400)"),
    ("sod", 400, "Sod (400)"),
    ("shu_osher", 400, "Shu--Osher (400)"),
    ("vortex", 40, "Vortex ($40^2$)"),
    ("riemann", 60, "Riemann ($60^2$)"),
]:
    results = [get(c, n, 0.9, m) for m in methods]
    assert all(results)
    rows.append(
        [case_label]
        + [count(r) for r in results]
        + [exp(r["error_mean"]) for r in results]
    )

comparison = table(
    "RHS evaluations and mean absolute errors at $\\sigma=0.9$. For each "
    "test the spatial grid and reference are shared across methods.",
    "tab:comparison",
    "lrrrrrr",
    r"& \multicolumn{3}{c}{RHS evaluations} & \multicolumn{3}{c}{Mean "
    r"absolute error} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7} Test & RK & HB "
    r"& LMM & RK & HB & LMM",
    rows,
)

rows = []
for c, n, case_label in [
    ("r123", 200, "1-2-3 (200)"),
    ("leblanc", 800, "Leblanc (800)"),
    ("sedov", 201, "Sedov (201)"),
]:
    results = [get(c, n, 0.9, m) for m in methods]
    assert results[0] and results[1]
    rows.append(
        [case_label]
        + [count(r) for r in results]
        + [exp(results[1]["min_rho"]), exp(results[1]["min_p"])]
    )

positivity = table(
    "Positivity-preserving Euler tests at $\\sigma=0.9$: RHS evaluations "
    "and minima over evaluated HB states. A dash denotes an unreported "
    "configuration.",
    "tab:pp",
    "lrrrrr",
    r"Test & RK & HB & LMM & $\min\rho$ (HB) & $\min p$ (HB)",
    rows,
)
(analysis_dir / "comparison_tables.tex").write_text(
    sigma + jump + comparison + positivity
)

plt.rcParams.update(
    {
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

fig, ax = plt.subplots(figsize=(5.6, 3.6), layout="constrained")

for m, marker, style in zip(methods, ["s", "o", "^"], ["--", "-", "-."]):
    results = [get("smooth", n, 0.9, m) for n in (50, 100, 200, 400)]
    ax.loglog(
        [r["nf"] for r in results],
        [r["error_mean"] for r in results],
        marker=marker,
        ls=style,
        label=label[m],
    )

ax.set(xlabel="RHS evaluations", ylabel="Mean absolute error")
ax.grid(which="major", alpha=0.25)
ax.legend(frameon=False)
fig.savefig(analysis_dir / "figures/work_precision.pdf")
plt.close(fig)

# Compare the published coefficients with numerical LP bounds.
sys.path.insert(0, str(ROOT / "code"))

from threshold_bound import R


fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
bounds = {}

for n, marker in [(7, "o"), (8, "s")]:
    d = json.loads((ROOT / f"configs/table_k2_s{n}_p5_fine_pol.json").read_text())
    q = d["q"]
    results = [R(n, 5, x) for x in q]
    bounds[str(n)] = dict(q=q, r=d["C"], R=results)
    (line,) = ax.plot(q, np.array(d["C"]) / n, marker=marker, label=f"HB-{n}")
    ax.plot(
        q,
        np.array(results) / n,
        ":",
        color=line.get_color(),
        label=f"Linear bound, s={n}",
    )

ax.axhline(0.6, ls="--", color="0.25", label="SSPRK(10,4)")
ax.set(xlabel="Step-size ratio q", ylabel="Effective SSP coefficient")
ax.legend(frameon=False, ncol=2, fontsize=8)
ax.grid(alpha=0.2)
fig.savefig(analysis_dir / "figures/ssp_coefficients.pdf")
plt.close(fig)
(audit_dir / "linear_bounds_B6.json").write_text(json.dumps(bounds, indent=2) + "\n")
for stale in ("cost_ratios.pdf", "riemann_density.pdf"):
    (analysis_dir / "figures" / stale).unlink(missing_ok=True)

cols = [
    "case",
    "N",
    "sigma",
    "method",
    "nf",
    "error_mean",
    "steps",
    "restarts",
    "rejected",
    "rk_steps",
    "lp_solves",
    "min_rho",
    "min_p",
    "tvmax",
    "cpu_s",
    "reference",
    "finite",
    "controller_sha256",
    "table_sha256",
]

with (audit_dir / "regression_B6.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(records)

print("records", len(records), "success", len(data), "best Sod", best)
