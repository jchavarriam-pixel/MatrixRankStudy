"""Run the article analyses in separate processes using the active interpreter."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MAIN = ["integrar_lup_resultados", "resumir_25_metodos", "validar_25_metodos",
        "revisar_comparaciones", "figuras_campana_actual", "figuras_escalabilidad",
        "figuras_revision_adicionales", "tmp/figura1_un_decimal", "tmp/figura_pareto_etiquetas"]
EXTRA = ["analizar_confirmacion_adicional", "validar_confirmacion_adicional",
         "figuras_confirmacion_adicional"]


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
