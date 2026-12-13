"""Check the completeness of supplemental measurements without assuming the published winners."""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent / "analisis_confirmacion_adicional"


def main():
    """Check pairing of the same inputs across sessions and scales."""
    df = pd.read_csv(DATA / "por_matriz.csv", low_memory=False)
    for kind, methods, count in [("temporal", {"M1","M10","M11","M17","M21"}, 2250),
                                 ("fiabilidad", {"M1","M10","M14","M17","M21"}, 1920)]:
        part = df[df.kind == kind]
        key = "trial_session" if kind == "temporal" else "scale"
        levels = {1, 2, 3} if kind == "temporal" else {1e-8, 1., 1e8}
        if (set(part.method) != methods or set(part[key]) != levels or part.base_id.nunique() != count
                or len(part) != count * len(methods) * 3 or part.duplicated(["base_id","method",key]).any()):
            raise ValueError(f"Unpaired records in {kind}")
    print("Validated temporal and spectral pairing.")


if __name__ == "__main__":
    main()
