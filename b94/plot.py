from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent
x = pd.read_csv(P / "ablation.csv")
tr = json.loads((P / "traces.json").read_text())
ms = json.loads((P / "multistart_raw.json").read_text())
summary = pd.read_csv(P / "multistart.csv")

plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "figure.dpi": 150})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(P / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(P / (name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


for case in ["smooth100", "pme32", "jump_up200"]:
    k = f"{case}_0.9_Q12"
    a = tr[k]
    t = np.array([v["t"] - v["h"] for v in a])
    h = np.array([v["h"] for v in a])
    d = np.array([v["input_D"] for v in a])
    r = np.array([v["r"] for v in a])
    hb = np.array([v["kind"] == "hb" for v in a])
    edges = np.r_[t, a[-1]["t"]]

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.stairs(h, edges, label="Accepted step $h$", lw=1.6)
    ax.stairs(d, edges, label="Recorded input FE bound $D$", lw=1.3)
    ax.stairs(
        np.where(hb, 0.9 * r * d, np.nan),
        edges,
        label=r"$0.9r(q)D$ (HB input screen)",
        alpha=0.8,
    )
    ax.scatter(t[~hb], h[~hb], s=20, marker="x", label="RK startup/fallback", zorder=4)

    ax.set(
        xlabel="Time at start of step",
        ylabel="Step size",
        title={
            "smooth100": "Smooth advection, $N=100$",
            "pme32": "Porous medium, $N=32$",
            "jump_up200": "Abrupt increase in FE bound",
        }[case],
    )
    ax.legend(fontsize=8)
    save(fig, case + "_steps")

fig, ax = plt.subplots(figsize=(7, 3.6))
qs = json.loads((P / "protocol.json").read_text())["tables"]["Q12"]
xx = np.arange(len(qs))
keys = ["smooth100_0.9_Q12", "pme32_0.9_Q12", "jump_up200_0.9_Q12"]

for i, k in enumerate(keys):
    z = [v["q"] for v in tr[k] if v["kind"] == "hb"]
    ax.bar(
        xx + (i - 1) * 0.25,
        [100 * z.count(q) / len(z) for q in qs],
        0.25,
        label=k.split("_")[0] if not k.startswith("jump") else "jump up",
    )

ax.set_xticks(xx, [str(q) for q in qs], rotation=45)
ax.set(ylabel="Accepted HB steps (%)", xlabel="Step-size ratio")
ax.legend()
save(fig, "ratio_histogram")

p = x.pivot(index=["case", "sigma"], columns="table", values="rhs")
fig, ax = plt.subplots(figsize=(8.3, 4.1))
xx = np.arange(len(p))
for i, k in enumerate(["Q3", "Q5", "Q7"]):
    ax.bar(xx + (i - 1) * 0.25, 100 * (p[k] / p.Q12 - 1), 0.25, label=k)
ax.axhline(0, color="black", lw=0.7)
ax.set_xticks(xx, [f"{a}\n{b:g}" for a, b in p.index], rotation=45, ha="right")
ax.set(ylabel="RHS change relative to Q12 (%)")
ax.legend()
save(fig, "ratio_ablation")

fig, ax = plt.subplots(figsize=(6.5, 3.5))
labels = []
for i, r in summary.iterrows():
    a = [z["C"] for z in ms if z["s"] == r.s and z["q"] == r.q and z["C"] is not None]
    ax.scatter(
        np.full(len(a), i) + np.linspace(-0.13, 0.13, len(a)), a, s=13, alpha=0.7
    )
    ax.plot(i, r.continuation, "k_", ms=18)
    ax.plot(i, max(r.continuation, r.polished), "kD", ms=4)
    labels.append(f"{r.s:g}, {r.q:g}")

ax.set_xticks(range(len(labels)), labels)
ax.set(xlabel="Stages, ratio", ylabel="Reported candidate SSP coefficient")
ax.plot([], [], "k_", ms=14, label="Continuation")
ax.plot([], [], "kD", ms=4, label="Retained after polishing")
ax.legend(fontsize=8)
save(fig, "multistart")

tm = pd.read_csv(P / "advection_temporal.csv")
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for q in ["Q3", "Q5", "Q7", "Q12"]:
    a = tm[tm.table == q]
    ax.semilogy(a.N, a.time_error, "o-", label=q)

ax.set(xlabel="Spatial grid N", ylabel=r"Temporal $L^1$ error", xticks=[50, 100, 200])
ax.legend()
save(fig, "ablation_temporal")
