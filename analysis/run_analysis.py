"""Run the article analyses in separate processes using the active interpreter."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MAIN = ["extract_measurements", "summarize_methods", "validate_main_results",
        "compare_variants", "plot_main_results", "plot_scalability",
        "plot_comparisons", "figure_scripts/plot_family_recovery", "figure_scripts/plot_pareto"]
EXTRA = ["analyze_additional_tests", "validate_additional_results",
         "plot_additional_results"]


def configure():
    """Set thread limits before importing native numerical libraries."""
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PYTHONUTF8"] = "1"


def main():
    """Stop on the first failed audit instead of plotting stale output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["main", "additional", "all"])
    args = parser.parse_args()
    configure()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Run without Python optimization so audit assertions remain enabled.")
    scripts = {"main": MAIN, "additional": EXTRA, "all": MAIN + EXTRA}
    for name in scripts[args.action]:
        print(f"Running {name}", flush=True)
        subprocess.run([sys.executable, str(ROOT / (name + ".py"))], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
