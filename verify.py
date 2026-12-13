"""Check the two designs and run all 25 methods on small, disposable inputs."""
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "Nuevas propuestas"
EXTRA = MAIN / "Confirmacion adicional"
sys.path[:0] = [str(MAIN), str(EXTRA)]
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"


def main():
    """Check native library access, registry order, data pairing and workbook export."""
    import numpy as np
    import scipy
    from campana_nocturna import estimate, run_campaign, validate_plan
    from diseno import sizes
    from experimento_10_matrices import method_registry

    print("Python", sys.version.split()[0], "NumPy", np.__version__, "SciPy", scipy.__version__, flush=True)
    plan = json.loads((MAIN / "plan_articulo.json").read_text(encoding="utf8"))
    registry = method_registry()
    names = [name for name, _, _ in registry]
    validate_plan(plan, names)
    if len(names) != 25 or any(stage["methods"] != names for stage in plan["stages"]):
        raise ValueError("Method names or registry order changed.")
    if estimate(plan) != (26355, 2635500):
        raise ValueError("Unexpected main plan size.")
    if getattr(sys.modules.get("LUP_cythons"), "__file__", None):
        raise RuntimeError("Use a clean environment without the optional LUP extension.")
    print("Additional plan", sizes(json.loads((EXTRA / "plan_confirmacion.json").read_text(encoding="utf8"))))
    # Reduce only this in-memory copy. A new database is created for every test.
    plan.update(repetitions=2, warmup=1, max_hours=0, snapshot_minutes=0, prevent_sleep=False)
    plan["stages"] = [dict(name="Smoke", matrices=1, families=["gaussian"], fractions=[0.5, 1.0],
                           shapes=[[12, 18], [18, 12]], methods=names)]
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "smoke.xlsx"
        result = run_campaign(plan, target)
        db = sqlite3.connect(target.with_suffix(".sqlite"))
        try:
            counts = dict(db.execute("SELECT method,count(*) FROM observations WHERE status='OK' AND ns>0 GROUP BY method"))
            failures = db.execute("SELECT DISTINCT method,status,error FROM observations WHERE status!='OK'").fetchall()
        finally:
            db.close()
        if (result["status"] != "COMPLETA" or not target.exists() or failures
                or counts != {name: 8 for name in names}):
            raise RuntimeError(f"Smoke test failed. Inspect native LAPACK support and workbook export. {failures}")
    print("OK | 25 methods | 4 matrices | 200 timed calls | SQLite + Excel")


if __name__ == "__main__":
    main()
