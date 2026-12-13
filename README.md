# MatrixRankStudy

How much time can a rank estimator save, and which exact ranks does it recover? This repository compares **25 implementations** across **14 matrix families**, using NumPy as the practical baseline. It distinguishes the ideal rank of the mathematical construction from the numerical rank of the stored array.

[English user manual (PDF)](docs/user_manual_en.pdf) · [English LaTeX source](docs/user_manual_en.tex) · [Spanish user manual (PDF)](docs/user_manual_es.pdf) · [Spanish LaTeX source](docs/user_manual_es.tex) · [English method and code guide](CODE.md) · [Study design](docs/REPRODUCIBILITY.md)

**Study authors**

Jeffry Chavarría-Molina, Pablo Soto-Quirós and Juan José Fallas-Monge

School of Mathematics, Instituto Tecnológico de Costa Rica, Cartago 30101, Costa Rica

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
- The GUI requires Tk. Batch commands work without the graphical interface. The interface and some report labels remain in Spanish. The plan values and internal identifiers are unchanged because they determine how cases are generated and matched.

## 2. Run the main experiment

```sh
python "benchmarks/run_campaign.py" --plan "benchmarks/study_plan.json" --output "benchmarks/study_results.xlsx"
```

Use the supplied [article plan](benchmarks/study_plan.json). The defaults in the interactive and historical example programs differ. The full run is computationally intensive. Allow multiple sessions and several GB of free space for the database, workbook, analysis and temporary files.

If you have a checkpoint from before the English file renaming, resume it in the original checkout (commit `8ba4100`). The runner fingerprints source files, including their names. Use a new output path for a fresh run.

Repeat the same command after a `PAUSADA` status. Keep the SQLite file, source code, environment and plan unchanged. A workbook is an export. The database is the checkpoint. Close Excel before exporting again. After `COMPLETA` check for failed measurements before interpreting the results.

## 3. Run the additional experiments

```sh
python "benchmarks/additional_tests/run_additional_tests.py" --describe
python "benchmarks/additional_tests/run_additional_tests.py" --run ambas --hours 12
```

Repeat the second command until both parts finish. Use `--run temporal` or `--run fiabilidad` to run a single part. Keep the default output directory. See the [additional plan](benchmarks/additional_tests/additional_plan.json).

## 4. Audit, summarize and plot

```sh
python "analysis/run_analysis.py" all
```

Choose `main` or `additional` instead of `all` when only that part is complete. Run with Python assertions enabled. The analysis writes the following outputs beneath `analysis`.

| Directory | Start here |
| --- | --- |
| `main_results` | `stage_results.csv` uses `paper_id` for M1–M25. `criteria.csv` reports C1–C4 and retains exact ties. |
| `comparisons` | Paired variant contrasts, the ID map and sensitivity to omitting each family. |
| `additional_results` | Session summaries, per-matrix results, scale sensitivity and spectral diagnostics. |
| `figures` | PDF and PNG plots, including the twelve figure files used in the article. |

These commands generate **new measurements**. Raw historical databases, workbooks, local environment logs and unpublished manuscript files are excluded. Use the fixed design to reproduce the experiment. Timings and borderline rank decisions may vary by platform.

## 5. Tests and individual use

```sh
python -m unittest discover -s "benchmarks"
python "benchmarks/additional_tests/smoke_tests.py"
```

To use M10 from a Python session started in `benchmarks`, run

```python
import numpy as np
from rankqr_lapack import rankqr_lapack

Z = np.array([[0., 1., 0.], [0., 0., 1.]])
assert rankqr_lapack(Z) == 2
```

For a custom campaign launch `python "benchmarks/rank_comparison_gui.py"`. Give custom outputs new names. The publication pipeline deliberately checks the complete article design.

## Attribution and reuse

The matrix examples draw on [Higham's Algorithm 694](https://doi.org/10.1145/114697.116805) and the [LAPACK DLATMS construction](https://www.netlib.org/lapack/explore-html/da/d00/dlatms_8f.html). The implementations evaluate combinations of established numerical routines. Method labels identify concrete programs and make no claim of algorithmic priority.

The unchanged `LUP_rank.py` comes from [Touqir Sajed's LUP-rank-computer](https://github.com/touqir14/LUP-rank-computer). Its [MIT license](external_lup/LICENSE) applies to that upstream component. No project-wide license has been assigned. When citing this implementation, record the repository URL and the exact Git commit.
