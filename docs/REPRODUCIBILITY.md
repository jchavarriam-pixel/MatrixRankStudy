# Replication protocol

## Scope and design

The main plan sets seed **20260911**, four timed repetitions per method and matrix, two warm-ups on first use of each method, stage and shape in a worker, one requested BLAS thread and a 120-second call limit. A new process may need to warm up again. The parent makes case IDs and 64-bit seeds from the configuration and sample identity. Do not change the spelling of a stage or the JSON representation of its fractions when reconstructing the inputs.

| Stage | Shapes | Samples per configuration | Planned matrices | Expected usable matrices |
| --- | ---: | ---: | ---: | ---: |
| Exploracion | 9 | 15 | 3,105 | 3,060 |
| Principal | 9 | 30 | 6,210 | 6,120 |
| Confirmacion | 9 | 60 | 12,420 | 12,240 |
| Escalabilidad | 7 | 30 | 4,620 | 4,620 |

The first three stages use the ordered Cartesian product of 50, 400 and 700. The last uses square orders 1000, 1500 and 2000 and both orientations of 250 by 1000 and 500 by 2000. The Pascal construction overflows for 400 by 700, 700 by 400 and 700 by 700 in the original binary64 experiment. Those 315 cases are excluded for every method. Pascal is absent from the last stage.

Only `gaussian`, `latms_rank_deficient` and `column_permuted` use fractions 0.1, 0.5, 0.9 and 1.0. For p equal to the smaller dimension, the target is `max(1, min(p, round(fraction * p)))`. Other families have full ideal rank. Ideal rank refers to the construction before rounding, almost surely for the continuous random models.

| Family | Construction |
| --- | --- |
| `gaussian` | Gaussian factors of the requested rank, or a direct normal draw at full rank. |
| `random_gaussian_full`, `random_uniform_full` | Independent standard normal or uniform entries in [−1,1]. |
| `random_rademacher_full` | Random signs with a nonsingular upper triangular leading square block. |
| `random_sparse_full` | Masked uniform entries with a strictly diagonally dominant leading block. The original diagonal enters the block row sum. Storage is dense. |
| `latms_geometric` | Random orthonormal frames and positive singular values from 1 to 10⁻¹⁴. |
| `latms_rank_deficient`, `column_permuted` | Positive spectrum from 1 to 10⁻⁶ followed by zeros, with an additional cyclic shift in the second family. |
| `hilbert`, `lotkin` | Reciprocal sums of indices. Lotkin replaces the first row by ones. |
| `kahan`, `grcar` | Scaled triangular construction at angle 1.2 and a banded Toeplitz construction. |
| `pascal`, `vandermonde` | Scaled binomial coefficients and increasing powers on equally spaced nodes. |

Permuting deterministic examples changes their layout while preserving the spectrum. Opposite rectangular orientations use distinct realizations. Numerical timing controls and the three pseudorandom streams inside the sampling and LU methods are specified in the source. Generation seeds are separate from those local method seeds.

## Reading the archive format

The public runner evaluates M2 directly within a new 25-method plan. The two historical labels for accelerated GETRF and external LUP were normalized. The public extractor expects one complete database and never joins an unrelated run or substitutes observations. For historical comparisons, distinguish paper IDs from array IDs.

| Internal ID in the main analysis | Paper ID |
| --- | --- |
| M15 | M1, NumPy |
| M14 | M2, external LUP |
| M01 through M13 | M3 through M15, in order |
| M16 through M25 | Unchanged |

The supplemental tables already use the paper IDs. The main arrays in `measurements.npz` have axes (usable matrix, registry position, repetition). Filter `matrices.csv` to `status == "OK"` before indexing. `ns` stores nanoseconds, `rank` stores the returned integer, `state` records validity, `order` records execution position and `session` identifies the run session. The expected shape is (26040, 25, 4).

## Metrics and checks

- An ideal hit requires a stable return across four calls and equality to the target. Report both gains and losses against NumPy. Mean absolute error is measured in units of rank.
- Within a configuration, divide the median NumPy matrix time by the median method matrix time. A matrix time is the median over its four calls. G is the weighted geometric mean of those ratios. Divide weight equally over shapes, then eligible families within each shape, then fractions within each family. T is the sum of all measured seconds. A higher G can coexist with a larger T.
- C1 maximizes unweighted ideal recovery. C2 maximizes G. C3 maximizes G subject to G > 1 and strictly more hits than M1. C4 maximizes G subject to G > 1 and zero losses of M1 hits. All four exclude M1–M3.
- Bootstrap summaries use 2,000 paired resamples within configurations, seed 20260917 for the main analysis and 20260924 for the timing sessions. The intervals are marginal. The family sensitivity plot keeps the article's two reference pairs fixed and separately recomputes the winner after each omission. A new machine can change the top pair.
- The additional temporal plan uses seed 20260922 and 2,250 matrices in three sessions, totaling 135,000 calls. The spectral plan uses seed 20260923 and 1,920 bases at three scales, totaling 115,200 calls. The six profiles are separated, weak Gram, strong Gram, below threshold, near threshold and above threshold. Each base uses a permuted diagonal or dense orthogonal layout.
- The numerical check requires agreement between the two singular-value routines and a relative margin strictly above 0.25 for each computed spectrum and the prescribed one. Keep boundary cases for ideal recovery. GESDD and GESVD in double precision provide an operational check, not an independent high-precision certificate.

## Reporting a replication

Record `git rev-parse HEAD`, `python -VV`, `python -m pip freeze` and `python -c "import numpy, scipy; numpy.show_config(); scipy.show_config()"`. Note CPU, operating system, power policy, BLAS thread settings and competing activity. The original main run used Python 3.12.11 and the additional runs used 3.12.14 on Windows 11. Both used NumPy 2.5.3 and SciPy 1.18.1. NumPy and SciPy used different OpenBLAS builds. Compare timings within an environment.

The original study observed 21,596 ideal hits for M17 and 19,890 for M1 across the four stages. These are descriptive cross-checks. The analysis recomputes winners and does not require these numbers. Keep records of failures and platform differences. Review host names, paths and environment metadata before sharing locally generated logs.

## User manuals

From `docs`, run each command twice to resolve the section references and PDF bookmarks.

```sh
pdflatex -halt-on-error user_manual_en.tex
pdflatex -halt-on-error user_manual_es.tex
```

Install the English and Spanish Babel modules, Latin Modern, listings, fancyhdr, amsmath, microtype, booktabs, xcolor, geometry and hyperref. Both editions use the same method identifiers and commands.
