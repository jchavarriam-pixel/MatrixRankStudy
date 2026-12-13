"""Extract all 25 methods from one fresh run and audit their common case set.

The replication plan uses the current Python LUP adapter directly. Column 13
(zero based) contains M2, while column 14 is the NumPy denominator. Never
fill a missing measurement, silently drop a failed method or rescale a time.
"""
from pathlib import Path
import json
import sqlite3

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analisis_25_metodos"
SOURCE = ROOT.parent / "Nuevas propuestas" / "resultados_campana_nocturnaBueno.sqlite"
PLAN = SOURCE.with_name("plan_articulo.json")


def extract(source=SOURCE, output=OUT, plan_path=PLAN):
    """Read committed calls, validate the complete design, then write aligned arrays."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    methods = plan["stages"][0]["methods"]
    if len(methods) != 25 or methods[13:15] != ["LUP_otro_articulo", "NumPy matrix_rank"]:
        raise ValueError("Unexpected registry order. Restore plan_articulo.json.")
    if any(stage["methods"] != methods for stage in plan["stages"]):
        raise ValueError("The article analysis requires one method order across stages.")
    db = sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity check failed.")
        meta = dict(db.execute("SELECT key, value FROM meta"))
        spec = json.loads(meta["specification"])
        if spec["plan"] != plan:
            raise ValueError("This database does not match the supplied replication plan.")
        cases = pd.read_sql_query("SELECT * FROM cases ORDER BY stage,id", db)
        valid = cases[cases.status == "OK"]
        expected = {"Exploracion": 3060, "Principal": 6120, "Confirmacion": 12240, "Escalabilidad": 4620}
        excluded = cases[cases.status != "OK"]
        if (valid.groupby("stage").size().to_dict() != expected or len(excluded) != 315
                or not excluded.status.eq("EXCLUIDA").all() or not excluded.family.eq("pascal").all()):
            raise ValueError("Incomplete design or unexpected exclusions. Check cases before analysis.")
        ids = {cid: i for i, cid in enumerate(valid.id)}
        columns = {name: j for j, name in enumerate(methods)}
        shape = (len(ids), len(methods), plan["repetitions"])
        arrays = {key: np.zeros(shape, dtype=dtype) for key, dtype in
                  [("ns", "i8"), ("rank", "i4"), ("state", "i1"), ("order", "i2"), ("session", "i4")]}
        query = "SELECT case_id,method,repetition,status,rank,ns,execution_order,session FROM observations"
        for cid, name, rep, status, rank, ns, position, session in db.execute(query):
            k = (ids[cid], columns[name], rep - 1)
            if not 1 <= rep <= shape[2] or arrays["state"][k] or status != "OK" or rank is None or not ns or ns < 0:
                raise ValueError(f"Invalid observation {cid} / {name} / {rep} ({status})")
            for key, value in zip(("ns", "rank", "state", "order", "session"),
                                  (ns, rank, 1, position, session)):
                arrays[key][k] = value
    finally:
        db.close()
    if not arrays["state"].all() or np.ptp(arrays["rank"], axis=2).any():
        raise ValueError("Missing calls or inconsistent ranks across repetitions.")
    output.mkdir(exist_ok=True)
    cases.to_csv(output / "matrices.csv", index=False)
    np.savez_compressed(output / "mediciones.npz", **arrays)
    report = dict(specification=spec, methods=methods, environment=json.loads(meta["environment"]),
                  recorded=int(np.prod(shape)), errors=[], source=source.name)
    (output / "auditoria_sqlite.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Validated", report["recorded"], "measurements.")


if __name__ == "__main__":
    extract()
