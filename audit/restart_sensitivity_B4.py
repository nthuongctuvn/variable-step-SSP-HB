"""Secondary growth-threshold sensitivity (not chosen using error)."""

import json

from ablation_B4 import ROOT, CASES, reference, run

out = {}

for name, maker, sigmas, allmethods in CASES:
    if name not in (
        "burgers200",
        "smooth50",
        "smooth100",
        "smooth200",
        "jump_up200",
        "jump_down200",
    ):
        continue

    D, ref, _ = reference(maker)

    for sigma in sigmas:
        k = f"{name}_s{sigma}"
        out[k] = {}
        for g in (1.125, 1.25):
            r = run(maker, f"restart_{g}", sigma, D, ref)
            r.pop("trace")
            out[k][str(g)] = r
            print(k, g, r["nf"], r["err_L1"], r["restarts"], flush=True)

(ROOT / "audit/restart_sensitivity_B4.json").write_text(
    json.dumps(out, indent=2, allow_nan=False) + "\n"
)
