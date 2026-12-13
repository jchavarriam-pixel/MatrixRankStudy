"""Recompute ideal recovery and elapsed time and report the four selection rules."""
from pathlib import Path
import numpy as np
import pandas as pd
from nomenclatura_articulo import IDS

DATA = Path(__file__).resolve().parent / "analisis_25_metodos"


def main():
    """Validate stage totals and retain every tie at full available precision."""
    summary = pd.read_csv(DATA / "resumen_etapas.csv", float_precision="round_trip")
    cases = pd.read_csv(DATA / "matrices.csv").query("status == 'OK'").reset_index(drop=True)
    with np.load(DATA / "mediciones.npz") as raw:
        ranks, ns = raw["rank"], raw["ns"]
    if ranks.shape != (26040, 25, 4) or np.any(ns <= 0) or np.ptp(ranks, axis=2).any():
        raise ValueError("Unexpected measurement array.")
    results = []
    for stage in cases.stage.unique():
        ix = cases.stage == stage
        hit = ranks[ix, :, 0] == cases.loc[ix, "expected"].to_numpy()[:, None]
        q = summary[summary.stage == stage].sort_values("method").copy()
        np.testing.assert_array_equal(q.hits, hit.sum(axis=0))
        np.testing.assert_array_equal(q.losses, (hit[:, [14]] & ~hit).sum(axis=0))
        np.testing.assert_allclose(q.total_s, ns[ix].sum(axis=(0, 2)) / 1e9, rtol=1e-10)
        q["paper"] = q.method.map(IDS)
        baseline = q.loc[q.paper == "M1", "hits"].item()
        c = q[~q.paper.isin(["M1", "M2", "M3"])]
        faster = c[c.G > 1]
        for criterion, values, key in [
            ("C1", c, "hits"), ("C2", c, "G"),
            ("C3", faster[faster.hits > baseline], "G"),
            ("C4", faster[faster.losses == 0], "G")
        ]:
            winners = values[values[key] == values[key].max()]
            results.append(dict(stage=stage, criterion=criterion,
                                paper_ids=",".join(winners.paper) or "none", score=values[key].max()))
    pd.DataFrame(results).to_csv(DATA / "criteria.csv", index=False)
    summary["paper_id"] = summary.method.map(IDS)
    summary.to_csv(DATA / "stage_results.csv", index=False)


if __name__ == "__main__":
    main()
