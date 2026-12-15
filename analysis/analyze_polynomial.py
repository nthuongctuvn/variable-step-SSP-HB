"""Generate temporal error and matched-cost analysis tables and figures."""

import sys
import pathlib as P
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = P.Path(__file__).resolve().parent
root = out.parent
advection_dir = root / "B91_final_results/advection"
timing_dir = root / "B91_final_results/timing"
results_dir = root / "B91_results"

advection_summary = pd.read_csv(advection_dir / "summary.csv")
full_results = pd.read_csv(results_dir / "full/summary.csv")
timings = pd.read_csv(timing_dir / "summary.csv")
matched = pd.read_csv(timing_dir / "matched_thresholds.csv")

methods = ["rk", "hb", "lmm", "poly85", "poly105"]
names = ["SSPRK(10,4)", "HB-VSS", "LMM-LP", "POLY85", "POLY105"]
labels = dict(zip(methods, names))
assert (
    len(advection_summary) == 60 and len(full_results) == 230 and len(timings) % 3 == 0
)

rows = []
for p in sorted(advection_dir.glob("smooth_*.json")):
    r = json.loads(p.read_text())
    u = np.load(p.with_name(p.stem + "_state.npy"))
    z = np.load(advection_dir / "references" / f'reference_{r["N"]}.npz')
    assert abs(u[-1] - r["t_end"]) < 1e-10

    u = u[:-1]
    time_error = u - z["mol"]
    space_error = z["mol"] - z["exact"]
    total_error = u - z["exact"]
    assert np.isfinite(u).all()
    assert u.shape == z["mol"].shape

    errors = [np.mean(abs(x)) for x in (time_error, space_error, total_error)]
    assert np.allclose(
        errors,
        [r["error_time_L1"], r["error_space_L1"], r["error_total_L1"]],
        rtol=1e-9,
        atol=1e-18,
    )

    r.update(
        recomputed_time=errors[0],
        recomputed_space=errors[1],
        recomputed_total=errors[2],
        cancel_recomputed=1 - errors[2] / (errors[0] + errors[1]),
        cosine=(
            np.dot(time_error, space_error)
            / (np.linalg.norm(time_error) * np.linalg.norm(space_error))
        ),
        error_proxy=max(errors[0], r["heuristic_L1_resolution"]),
    )
    rows.append(r)

advection = pd.DataFrame(rows)
assert len(advection) == 60
advection.to_csv(out / "advection_verified.csv", index=False)

assert len(timings.groupby(["method", "sigma"])) == len(timings) // 3
for _, g in timings.groupby(["method", "sigma"]):
    assert len(g) == 3 and g.nf.nunique() == 1

for _, r in matched[matched.eligible].iterrows():
    g = timings[(timings.method == r.method) & (timings.sigma == r.sigma)]
    assert (
        len(g) == 3
        and g.error_L1.max() <= r.target
        and np.isclose(g.cpu_s.median(), r.cpu_median_s)
    )

matched.to_csv(out / "matched_cpu.csv", index=False)

thresholds = []
for n, targets in [
    (100, [1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11]),
    (400, [1e-9, 1e-10, 1e-11, 1e-12, 1e-13]),
]:
    for target in targets:
        for m in methods:
            g = advection[
                (advection.N == n)
                & (advection.method == m)
                & (advection.error_proxy <= target)
            ].sort_values("nf")
            thresholds.append(
                dict(
                    N=n,
                    target=target,
                    method=m,
                    nf=g.iloc[0].nf if len(g) else np.nan,
                    sigma=g.iloc[0].sigma if len(g) else np.nan,
                    resolved=g.iloc[0].time_error_resolved if len(g) else None,
                )
            )

thresholds = pd.DataFrame(thresholds)
thresholds.to_csv(out / "advection_thresholds.csv", index=False)
full_results[full_results.sigma == 0.9].to_csv(out / "same_sigma.csv", index=False)

pme = full_results[(full_results.case == "pme") & (full_results.N == 64)]
print("PME rows", len(pme))

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)
markers = ["o", "s", "^", "D", "v"]
styles = ["--", "-", "-.", ":", "--"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(out / (name + ".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


for n in [100, 400]:
    for metric in ["time", "total"]:
        fig, ax = plt.subplots(figsize=(5.6, 3.8))
        d = advection[advection.N == n]

        for m, marker, style in zip(methods, markers, styles):
            g = d[d.method == m].sort_values("nf")
            y = g.error_proxy if metric == "time" else g.recomputed_total
            (line,) = ax.loglog(g.nf, y, marker=marker, ls=style, label=labels[m], ms=4)
            if metric == "time":
                q = g[~g.time_error_resolved]
                ax.scatter(
                    q.nf,
                    q.error_proxy,
                    marker="v",
                    facecolors="white",
                    edgecolors=line.get_color(),
                    s=60,
                    zorder=5,
                )

        if metric == "time":
            ax.axhline(
                d.heuristic_L1_resolution.iloc[0],
                color="gray",
                ls=":",
                label="Resolution indicator",
            )
        else:
            ax.axhline(
                d.recomputed_space.iloc[0], color="gray", ls=":", label="Spatial error"
            )

        ax.set(
            xlabel="RHS evaluations",
            ylabel=f"{metric.capitalize()} $L^1$ error",
            title=f"Smooth advection, N={n}",
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2, which="major")
        save(fig, f"advection_{n}_{metric}")

fig, ax = plt.subplots(figsize=(5.6, 3.8))
for m, marker, style in zip(methods, markers, styles):
    g = pme[pme.method == m].sort_values("nf")
    ax.loglog(g.nf, g.error_L1, marker=marker, ls=style, label=labels[m], ms=4)

ax.set(
    xlabel="RHS evaluations", ylabel="Temporal $L^1$ error", title="Porous medium, N=64"
)
ax.legend(fontsize=8)
ax.grid(alpha=0.2)
save(fig, "pme_work_precision")

fig, ax = plt.subplots(figsize=(6, 3.8))
xs = np.arange(3)
width = 0.15

for i, m in enumerate(methods):
    g = matched[(matched.method == m) & matched.eligible].sort_values(
        "target", ascending=False
    )
    ax.bar(
        np.array([{1e-8: 0, 1e-10: 1, 1e-11: 2}[v] for v in g.target])
        + (i - 2) * width,
        g.cpu_median_s,
        width,
        label=labels[m],
        yerr=[g.cpu_median_s - g.cpu_min_s, g.cpu_max_s - g.cpu_median_s],
        capsize=2,
    )

ax.set_yscale("log")
ax.set_xticks(xs, ["$10^{-8}$", "$10^{-10}$", "$10^{-11}$"])
ax.set(xlabel="Error threshold", ylabel="CPU time (s)", title="Porous medium, N=64")
ax.legend(fontsize=8)
save(fig, "pme_matched_cpu")

fig, ax = plt.subplots(figsize=(5.6, 3.6))
for n, style in [(100, "-"), (400, "--")]:
    g = advection[(advection.N == n) & (advection.method == "hb")].sort_values("sigma")
    ax.plot(g.sigma, g.cancel_recomputed, marker="o", ls=style, label=f"N={n}")

ax.set(
    xlabel="Safety factor",
    ylabel="Cancellation index",
    ylim=(0, 1),
    title="HB-VSS: spatial–temporal cancellation",
)
ax.legend()
ax.grid(alpha=0.2)
save(fig, "hb_cancellation")

print("recomputed", len(advection), "unresolved", sum(~advection.time_error_resolved))
print(
    advection[(advection.method == "hb") & (advection.sigma == 0.9)][
        ["N", "cancel_recomputed", "cosine"]
    ]
)
print(
    "max timing max/min",
    timings.groupby(["method", "sigma"]).cpu_s.agg(lambda x: x.max() / x.min()).max(),
)
print(
    matched[matched.eligible].pivot(
        index="target", columns="method", values="cpu_median_s"
    )
)

print("range RHS savings")
rhs_counts = full_results[full_results.sigma == 0.9].pivot(
    index=["case", "N"], columns="method", values="nf"
)
print(
    (1 - rhs_counts.hb / rhs_counts.poly85).agg(["min", "max"]),
    (1 - rhs_counts.hb / rhs_counts.poly105).agg(["min", "max"]),
)

print("B91 timing speedups")
timing_medians = pd.read_csv(results_dir / "timing/timing_medians.csv")
print(timing_medians.columns)
