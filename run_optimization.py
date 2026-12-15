"""Re-run the 96 starts and polishing independently of the released tables."""

import argparse
import os
import sys
import json
import shutil
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
work = ROOT / "optimization_runs"
work.mkdir(exist_ok=True)
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

os.environ["PYTHONPATH"] = (
    str(ROOT / "code") + os.pathsep + os.environ.get("PYTHONPATH", "")
)


def run(t):
    s, q, seed = t
    p = work / "ms" / f"s{s}_q{q}_seed{seed}.json"
    if p.exists():
        a = json.loads(p.read_text())
        assert (a["s"], a["q"], a["seed"]) == t
        return

    subprocess.run(
        [sys.executable, str(ROOT / "code/ms_one.py"), str(s), str(q), str(seed)],
        cwd=work,
        check=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()

    cfg = json.loads((ROOT / "configs/experiment_plan.json").read_text())["multistart"]
    jobs = [
        (s, q, i) for s in cfg["stages"] for q in cfg["ratios"] for i in cfg["seeds"]
    ]

    for s in cfg["stages"]:
        f = f"table_k2_s{s}_p5_fine_pol"
        seed = ROOT / "configs/optimization_seeds" / f"{f}_v1.json"
        shutil.copyfile(seed, work / f"{f}_v1.json")
        shutil.copyfile(seed, work / f"{f}.json")

    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(run, jobs))
    subprocess.run(
        [sys.executable, str(ROOT / "code/merge_multistart.py")], cwd=work, check=True
    )
    subprocess.run(
        [sys.executable, str(ROOT / "b94/run.py"), "multistart"], cwd=ROOT, check=True
    )

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "code/canonical_tables.py"),
            str(work),
            str(work / "candidate_canonical"),
        ],
        cwd=work,
        check=True,
    )
    print(
        "Generated candidate tables do not replace the "
        "authoritative published coefficients."
    )
