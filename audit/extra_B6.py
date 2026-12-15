import os

from regression_B6 import run

from concurrent.futures import ProcessPoolExecutor, as_completed

if __name__ == "__main__":
    tasks = [(name, n, 0.9, "lmm") for name, n in [("leblanc", 800), ("sedov", 201)]]

    # Only RK and HB use all six safety factors for Leblanc.
    tasks += [
        ("leblanc", 800, s, m)
        for s in (0.8, 0.85, 0.95, 0.98, 1.0)
        for m in ("rk", "hb")
    ]

    with ProcessPoolExecutor(
        max_workers=int(os.environ.get("HBSSP_JOBS", "4"))
    ) as pool:
        for f in as_completed([pool.submit(run, t) for t in tasks]):
            r = f.result()
            assert "failure" not in r, r

            print(
                r["case"],
                r["N"],
                r["sigma"],
                r["method"],
                r.get("nf"),
                r.get("failure"),
                flush=True,
            )
