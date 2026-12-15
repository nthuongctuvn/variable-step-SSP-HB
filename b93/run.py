import os
import sys
import json
import time
import csv
import hashlib
import platform
import inspect
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "audit"), str(ROOT / "code")]

import ablation_B4 as B

import numpy as np

R = B.R
OUT = ROOT / "b93/results"
OUT.mkdir(exist_ok=True)

# Apply the retry margin only in this experiment, leaving the benchmark intact.
source = inspect.getsource(R.rk_step_c)
retry_limit = "limit = min(limit, np.nextafter(h, 0.0))"
if source.count("admissible=None") != 1 or source.count(retry_limit) != 1:
    raise RuntimeError("Check the retry experiment against rk_step_c")

source = source.replace("admissible=None", "admissible=None, eta=1.0")
source = source.replace(
    retry_limit,
    """st.setdefault("retry_ratios", []).append(
                    float(min(np.nextafter(h, 0.0), eta * sigma * C_RK * D) / h)
                )
                limit = min(limit, np.nextafter(h, 0.0), eta * sigma * C_RK * D)""",
)

ns = dict(vars(R))
exec(source, ns)
step = ns["rk_step_c"]


def run(task):
    name, sigma, eta = task
    f, u, T, _, ref, extract, _, refkind, _ = (
        B.euler("sod") if name == "sod" else B.pp("leblanc", 800)
    )
    st = R._stats(None)
    check = R._check_for(f, None)
    y = np.asarray(u, float)
    t = 0.0
    start = time.process_time()
    fy, dy = R._eval(f, y, st, check)
    steps = []
    max_retries = 0
    reject_rhs = 0

    while t < T:
        old = st["rejected"]
        nf = st["nf"]
        y, h, fy, dy = step(f, y, fy, dy, T - t, sigma, st, admissible=check, eta=eta)
        t = R._advance(t, h, T, st, y)
        st["steps"] += 1
        steps.append(h)
        max_retries = max(max_retries, st["rejected"] - old)
        reject_rhs += st["nf"] - nf - 10

    r = {k: v for k, v in st.items() if k not in ("after_step", "retry_ratios")}
    rat = st.get("retry_ratios", [])

    r.update(
        case=name,
        sigma=sigma,
        eta=eta,
        cpu_s=time.process_time() - start,
        error_mean=float(np.mean(abs(extract(y) - ref))) if ref is not None else None,
        finite=bool(np.all(np.isfinite(y))),
        max_retries_per_step=max_retries,
        rejected_rhs=reject_rhs,
        retry_ratio_median=float(np.median(rat)) if rat else None,
        retry_ratio_max=max(rat) if rat else None,
        retry_ratio_min=min(rat) if rat else None,
        min_h=min(steps),
        max_h=max(steps),
        reference=refkind,
        python=platform.python_version(),
        numpy=np.__version__,
        controller_sha256=hashlib.sha256(Path(R.__file__).read_bytes()).hexdigest(),
    )
    if name == "leblanc":
        r.update(
            min_rho=float(f.__self__.stats["min_rho"]),
            min_p=float(f.__self__.stats["min_p"]),
        )

    assert r["finite"] and r["violations"] == 0 and t == T and reject_rhs >= 0
    p = OUT / f"{name}_{sigma}_{eta}.json"
    p.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    np.save(OUT / f"{name}_{sigma}_{eta}.npy", y)

    return r


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed

    tasks = [
        (n, s, e)
        for n in ("sod", "leblanc")
        for s in (1.0, 0.98, 0.9)
        for e in ((1.0, 0.99, 0.95, 0.9) if s == 1 else (1.0, 0.95))
    ]
    if len(sys.argv) > 1:
        tasks = [t for t in tasks if t[0] == sys.argv[1]]

    with ProcessPoolExecutor(
        max_workers=int(os.environ.get("HBSSP_JOBS", "4"))
    ) as pool:
        for fut in as_completed([pool.submit(run, t) for t in tasks]):
            r = fut.result()
            print(
                r["case"],
                r["sigma"],
                r["eta"],
                r["nf"],
                r["rejected"],
                r["error_mean"],
                flush=True,
            )

    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    keys = list(dict.fromkeys(k for r in rows for k in r))

    with (OUT / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
