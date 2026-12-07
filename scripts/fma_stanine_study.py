"""Run the full stanine experiment and export its validation-selected inference bundle."""

import argparse
from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--after-training", action="store_true", help="Use the six completed training runs")
    parser.add_argument("--report", type=Path, default=Path("runs/fma-stanine-rankit/results.md"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    steps = [
        ("fma_stanine_train.py", "--device", args.device),
        ("fma_stanine_evaluate.py", "select"),
        ("fma_stanine_train.py", "--test-only", "--device", args.device),
        ("fma_stanine_evaluate.py", "test", "--report", str(args.report.resolve())),
        ("fma_stanine_export.py",),
    ]
    if args.after_training:
        steps = steps[1:]
    for script, *params in steps:
        print(" ".join([script, *params]), flush=True)
        subprocess.run([sys.executable, "-u", str(root / "scripts" / script), *params], cwd=root, check=True)
