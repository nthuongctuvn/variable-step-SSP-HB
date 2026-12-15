"""Merge the multi-start runs (ms/*.json) into the s = 7 and s = 8 tables.

For every entry the best start is polished (polish_tables2.polish: Gauss-Newton
on the positive Shu-Osher weights at fixed r, zero pattern kept) and replaces
the table entry only if, after polishing, its certified C exceeds the tabulated
value by more than 1e-6 (relative) and the order residual is below 1e-14.
Writes candidate tables and multistart_summary.json in the optimization work
directory.
"""

import glob
import json
import os
import shutil

import numpy as np

import msrk_so as MS
import optimize_error as O
import polish_tables2 as PT

runs = [json.load(open(f)) for f in sorted(glob.glob("ms/*.json"))]
summary = {}

for s in (7, 8):
    fn = f"table_k2_s{s}_p5_fine_pol.json"
    if json.load(open(fn)).get("representation"):
        raise ValueError(
            "Run multi-start merge on candidate tables in a separate directory, "
            "not the released canonical tables"
        )
    if not os.path.exists(fn.replace(".json", "_v1.json")):
        shutil.copy(fn, fn.replace(".json", "_v1.json"))
    t = json.load(open(fn.replace(".json", "_v1.json")))
    M = MS.MSRKSO(2, s, 5)
    MS._prep(M)
    O.M = M
    PT.M = M

    for q in sorted({r["q"] for r in runs if r["s"] == s}):
        cand = [r for r in runs if r["s"] == s and r["q"] == q and r["C"] is not None]
        j = t["q"].index(q)
        Ctab = t["C"][j]
        rec = dict(
            C_table=Ctab,
            n_starts=len([r for r in runs if r["s"] == s and r["q"] == q]),
            C_best_start=max((r["C"] for r in cand), default=None),
            replaced=False,
        )
        if cand:
            best = max(cand, key=lambda r: r["C"])
            z = MS.z_from_u(M, np.array(best["u"]), best["r"])
            S, T = M.ST(z[:-1], z[-1])
            S2, T2, res, C2 = PT.polish(S, T, q)
            rec.update(C_polished=C2, residual=res)
            if C2 > Ctab * (1 + 1e-6) and res < 1e-14:
                t["S"][j], t["T"][j], t["C"][j] = S2.tolist(), T2.tolist(), C2
                t["Ceff"][j] = C2 / s
                t["max_order_residual"][j] = res
                if "P" in t and "Q" in t:  # Shu-Osher form at r = C2 (1 - 1e-9)
                    r_ = C2 * (1 - 1e-9)
                    Mi = np.linalg.inv(np.eye(T2.shape[0]) + r_ * T2)
                    t["P"][j], t["Q"][j] = (r_ * Mi @ T2).tolist(), (Mi @ S2).tolist()
                    if "r_aux" in t:
                        t["r_aux"][j] = r_
                rec["replaced"] = True

        summary[f"s{s}_q{q}"] = rec
        print(
            f"s={s} q={q}: table {Ctab:.5f}  best start {rec['C_best_start']}  "
            f"polished {rec.get('C_polished')}  "
            f"residual {rec.get('residual')}  replaced={rec['replaced']}",
            flush=True,
        )

    json.dump(t, open(fn, "w"))

json.dump(summary, open("multistart_summary.json", "w"), indent=1)
