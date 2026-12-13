# MatrixRankStudy

How much time can a rank estimator save, and which exact ranks does it recover? This repository compares **25 implementations** across **14 matrix families**, using NumPy as the practical baseline. It distinguishes the ideal rank of the mathematical construction from the numerical rank of the stored array.

[Spanish user manual (PDF)](docs/manual_es.pdf) · [Standalone LaTeX source](docs/manual_es.tex) · [English method and code guide](CODE.md) · [Study design](docs/REPRODUCIBILITY.md)

## 1. Check the environment

The tested platform is 64-bit Windows with Python 3.12. The dependencies include NumPy 2.5.3 and SciPy 1.18.1. From a terminal, clone the repository and enter its root.

```sh
git clone https://github.com/jchavarriam-pixel/MatrixRankStudy.git
cd MatrixRankStudy
```

In Windows PowerShell, create a dedicated environment.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe verify.py
```

On a POSIX shell, use `python3.12 -m venv .venv` followed by `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python verify.py`. Native library discovery on other platforms is unverified. Run all remaining examples from the repository root with the environment activated. PowerShell users can run `.\.venv\Scripts\Activate.ps1`. On POSIX use `source .venv/bin/activate`.

The check exercises every method in a subprocess and discards the temporary files. Expect `OK | 25 methods | 4 matrices | 200 timed calls | SQLite + Excel`. Resolve any errors before starting the full study.

- **M11** calls DGEQP3RK through the LP64 ABI from the library shipped with SciPy. A different build can lack this symbol. Never point the adapter at an ILP64 library.
- **M2** uses the included upstream Python code and the Python helpers provided by the comparison program. Keep the optional Cython extension out of the environment. The upstream import from `numpy.core` can emit a deprecation warning.
- The GUI requires Tk. Batch commands work without the graphical interface. Spanish labels and file names are retained to preserve the original structure and run identifiers.

## 2. Run the main experiment

```sh
python "Nuevas propuestas/campana_nocturna.py" --plan "Nuevas propuestas/plan_articulo.json" --output "Nuevas propuestas/resultados_campana_nocturnaBueno.xlsx"
```

Use the supplied [article plan](Nuevas%20propuestas/plan_articulo.json). The defaults in the interactive and historical example programs differ. The full run is computationally intensive. Allow multiple sessions and several GB of free space for the database, workbook, analysis and temporary files.

Repeat the same command after a `PAUSADA` status. Keep the SQLite file, source code, environment and plan unchanged. A workbook is an export. The database is the checkpoint. Close Excel before exporting again. After `COMPLETA` check for failed measurements before interpreting the results.

## 3. Run the additional experiments

```sh
python "Nuevas propuestas/Confirmacion adicional/iniciar_confirmacion.py" --describe
python "Nuevas propuestas/Confirmacion adicional/iniciar_confirmacion.py" --run ambas --hours 12
```

Repeat the second command until both parts finish. Use `--run temporal` or `--run fiabilidad` to run a single part. Keep the default output directory. See the [additional plan](Nuevas%20propuestas/Confirmacion%20adicional/plan_confirmacion.json).

## 4. Audit, summarize and plot

```sh
python "nuevo artículo del rango/ejecutar_analisis_estable.py" all
```

Choose `main` or `additional` instead of `all` when only that part is complete. Run with Python assertions enabled. The analysis writes the following outputs beneath `nuevo artículo del rango`.

| Directory | Start here |
| --- | --- |
| `analisis_25_metodos` | `stage_results.csv` uses `paper_id` for M1–M25. `criteria.csv` reports C1–C4 and retains exact ties. |
| `revision_profunda` | Paired variant contrasts, the ID map and sensitivity to omitting each family. |
| `analisis_confirmacion_adicional` | Session summaries, per-matrix results, scale sensitivity and spectral diagnostics. |
| `figuras_revision` | PDF and PNG plots, including the twelve figure files used in the article. |

These commands generate **new measurements**. Raw historical databases, workbooks, local environment logs and unpublished manuscript files are excluded. Use the fixed design to reproduce the experiment. Timings and borderline rank decisions may vary by platform.

## 5. Tests and individual use

```sh
python -m unittest discover -s "Nuevas propuestas"
python "Nuevas propuestas/Confirmacion adicional/pruebas_rapidas.py"
```

To use M10 from a Python session started in `Nuevas propuestas`, run

```python
import numpy as np
from rankqr_lapack import rankqr_lapack

Z = np.array([[0., 1., 0.], [0., 0., 1.]])
assert rankqr_lapack(Z) == 2
```

For a custom campaign launch `python "Nuevas propuestas/comparador_rango_interfaz.py"`. Give custom outputs new names. The publication pipeline deliberately checks the complete article design.

## Attribution and reuse

The matrix examples draw on [Higham's Algorithm 694](https://doi.org/10.1145/114697.116805) and the [LAPACK DLATMS construction](https://www.netlib.org/lapack/explore-html/da/d00/dlatms_8f.html). The implementations evaluate combinations of established numerical routines. Method labels identify concrete programs and make no claim of algorithmic priority.

The unchanged `LUP_rank.py` comes from [Touqir Sajed's LUP-rank-computer](https://github.com/touqir14/LUP-rank-computer). Its [MIT license](Programa%20De%20otro%20art%C3%ADculo/LICENSE) applies to that upstream component. No project-wide license has been assigned. When citing this implementation, record the repository URL and the exact Git commit.
