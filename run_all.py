"""Reproduce the paper from input coefficients;
generate numerical reference solutions as needed.
"""

import argparse
import os
import sys
import subprocess
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

for k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[k] = "1"

os.environ["PYTHONPATH"] = (
    str(ROOT / "code") + os.pathsep + os.environ.get("PYTHONPATH", "")
)
os.environ["PYTHONUNBUFFERED"] = "1"


def verify_inputs():
    manifest = json.loads((ROOT / "configs/input_sha256.json").read_text())
    for f, h in manifest.items():
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f
    print("Verified all frozen coefficient/seed inputs.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument(
        "--stage",
        default="all",
        choices=[
            "all",
            "verify",
            "references",
            "optimization",
            "convergence",
            "ablation",
            "hyperbolic",
            "diffusion",
            "polynomial",
            "temporal",
            "retry",
            "ratio",
            "timing",
            "analysis",
        ],
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")

    a = ap.parse_args()
    assert a.jobs > 0
    os.environ["HBSSP_JOBS"] = str(a.jobs)
    j = str(a.jobs)

    stages = {
        "verify": (
            [],
            [
                ("audit/verify_canonical.py",),
                ("audit/test_controller.py",),
                ("audit/test_B4.py",),
                ("b91/test_poly.py",),
                ("b93/test_retry.py",),
            ],
        ),
        "references": ([], [("generate_references.py",)]),
        "optimization": ([], [("run_optimization.py", "--jobs", j)]),
        "convergence": (
            ["verify"],
            [("audit/convergence_B3.py",), ("audit/local_defect_B3.py",)],
        ),
        "ablation": (
            ["verify", "references"],
            [("audit/ablation_B4.py",), ("audit/restart_sensitivity_B4.py",)],
        ),
        "hyperbolic": (
            ["verify", "references"],
            [("audit/regression_B6.py",), ("audit/extra_B6.py",)],
        ),
        "diffusion": (
            ["verify"],
            [("audit/porous_medium_B5.py",), ("audit/verify_B5.py",)],
        ),
        "polynomial": (
            ["references", "diffusion"],
            [
                ("b91/run_b91.py", "full", "--jobs", j),
                ("b91/run_b91.py", "sensitivity", "--jobs", j),
            ],
        ),
        "temporal": (
            ["polynomial"],
            [("b91_final/run_final.py", "advection", "--jobs", j)],
        ),
        "retry": (["verify", "references"], [("b93/run.py",)]),
        "ratio": (["ablation", "diffusion"], [("b94/run.py",), ("b94/temporal.py",)]),
        "timing": (
            ["polynomial", "temporal"],
            [
                ("b91/run_b91.py", "timing", "--jobs", "1"),
                ("b91_final/run_final.py", "timing", "--jobs", "1"),
            ],
        ),
        "analysis": (
            [
                "optimization",
                "convergence",
                "ablation",
                "hyperbolic",
                "diffusion",
                "polynomial",
                "temporal",
                "retry",
                "ratio",
                "timing",
            ],
            [
                ("analysis/render_comparisons.py",),
                ("analysis/analyze_polynomial.py",),
                ("b94/plot.py",),
                ("analysis/generate_tables.py",),
            ],
        ),
    }

    done = set()
    marks = ROOT / "run_status"
    verify_inputs()
    if not a.dry_run:
        marks.mkdir(exist_ok=True)

    def run(name):
        if name in done:
            return

        deps, commands = stages[name]
        for dep in deps:
            run(dep)

        mark = marks / (name + ".done")
        if mark.exists() and not a.force and not a.dry_run:
            print("SKIP", name, flush=True)
            done.add(name)
            return

        for cmd in commands:
            print(name, sys.executable, *cmd, flush=True)
            if not a.dry_run:
                subprocess.run(
                    [sys.executable, str(ROOT / cmd[0]), *cmd[1:]],
                    cwd=ROOT / "code",
                    check=True,
                )

        if not a.dry_run:
            mark.write_text("completed\n")
        done.add(name)

    run("analysis" if a.stage == "all" else a.stage)


if __name__ == "__main__":
    main()
