# Source guide

The Python entry points retain the folder layout of the experiment. This guide uses paper IDs. Inputs are nonempty, finite, real float64 matrices. Each estimator returns a single integer. Work arrays may be overwritten inside a method. Data generation and external copies are outside the measured kernel.

## Estimators

Use the registry in matrix_experiment.py to load M2 with its Python helpers. For the other implementations the links identify the defining modules. The M1 link points to its NumPy adapter.

### M1 · NumPy SVD

[`numpy.linalg.matrix_rank`](benchmarks/matrix_experiment.py) · numpy.linalg.matrix_rank

Use the default singular-value threshold. This is the practical baseline for all speed ratios.

### M2 · External LUP

[`rank_revealing_LUP`](external_lup/LUP_rank.py) · scipy.linalg.lu

Normalize the tall input, factor with LU and resolve conflicting row pivots using the Python helpers.

### M3 · Accelerated RankLU

[`ranklu_accelerated`](benchmarks/ranklu_getrf_accelerated.py) · GETRF

Count compact LU diagonal entries above the fixed absolute threshold 1e-7. This timing control can miss off-diagonal pivots.

### M4 · Preordered LU

[`ranklu_preordered`](benchmarks/ranklu_getrf_preordered.py) · DGETRF

Sort columns by decreasing squared norm and save the input scale before overwriting the matrix.

### M5 · Adaptive rook LU

[`ranklu_adaptive`](benchmarks/ranklu_adaptive.py) · DGETRF, DSWAP, DGER

Accept a full LU count or restore the input and restart with rook elimination.

### M6 · Multistart LU

[`ranklu_multistart`](benchmarks/ranklu_multistart.py) · DGETRF

Retain the largest count over original, norm-sorted and seeded column orders. Stop at full rank.

### M7 · Gaussian-sketch LU

[`ranklu_randomized`](benchmarks/ranklu_randomized.py) · DGEMM, DGETRF

Mix the wide matrix with a cached Gaussian map and threshold the square LU using the original maximum dimension.

### M8 · LU with rook pivoting

[`ranklu_rook`](benchmarks/ranklu_rook.py) · DSWAP, DGER

Alternate column and row maxima. Check the global maximum before stopping on a small pivot.

### M9 · LU with complete pivoting

[`ranklu_complete`](benchmarks/ranklu_complete.py) · DSWAP, DGER

Find the global absolute maximum at every step and update the shrinking residual.

### M10 · Pivoted QR

[`rankqr_lapack`](benchmarks/rankqr_lapack.py) · DGEQP3

Count significant diagonal entries of the compact R factor without forming Q.

### M11 · Truncated QR

[`rankqr_geqp3rk`](benchmarks/rankqr_geqp3rk.py) · DGEQP3RK

Read the stopping rank K from the LP64 LAPACK routine with relative tolerance q times machine epsilon.

### M12 · GELSY

[`rank_gelsy`](benchmarks/rank_gelsy.py) · DGELSY

Obtain the effective rank from the least-squares driver using one zero right-hand side.

### M13 · Fast one-sided sampling

[`rank_sketch_adaptive`](benchmarks/rank_sketch_adaptive.py) · DGEMM, DGEQRF, DORGQR

Project a Gaussian sample with seed 0, retain a QR prefix and stop on a short block.

### M14 · Gram–Cholesky

[`rank_gram_pstrf`](benchmarks/rank_gram_pstrf.py) · DSYRK, DPSTRF

Form the upper triangle of the smaller Gram matrix and read the rank returned by pivoted Cholesky.

### M15 · Fast two-sided sampling

[`rankutv_blocked`](benchmarks/rankutv_blocked.py) · DGEMM, DGEQRF, DORGQR

Build a right basis from a transposed product with seed 1 before sampling the left range.

### M16 · Gaussian-sketch LU + QR

[`ranklu_randomized_qr`](benchmarks/ranklu_randomized.py) · DGEMM, DGETRF, DGEQP3

Accept M7 only at full rank. Otherwise apply M10 to the original input.

### M17 · Multistart LU + QR

[`ranklu_multistart_qr`](benchmarks/ranklu_multistart.py) · DGETRF, DGEQP3

Use M6 as a full-rank screen and replace deficient counts with M10 on the original matrix.

### M18 · Norm-selected LU panels

[`ranklu_blocked`](benchmarks/ranklu_blocked.py) · DGETRF, DSWAP, DTRSM, DGEMM

Partition the strongest columns into a panel. Use complete elimination on the unfactored residual if the panel is deficient.

### M19 · QR-selected LU panels

[`ranklu_blocked_qr`](benchmarks/ranklu_blocked.py) · DGEQP3, DGETRF, DSWAP, DTRSM, DGEMM

Use a pivoted QR permutation for panel selection, then apply the same LU panel update as M18.

### M20 · Adaptive LU with complete pivoting

[`ranklu_adaptive_complete`](benchmarks/ranklu_adaptive.py) · DGETRF, DSWAP, DGER

Return the full GETRF count or restore the input before applying complete elimination.

### M21 · Gram + QR

[`rank_gram_qr`](benchmarks/rank_gram_pstrf.py) · DSYRK, DPSTRF, DGEQP3

Accept M14 at full rank only. Recompute on the original matrix with M10 otherwise.

### M22 · Balanced one-sided sampling

[`rank_sketch_adaptive_balanced`](benchmarks/rank_sketch_adaptive.py) · DGEMM, DGEQP3, DORGQR, DNRM2

Use pivoted QR and remove the existing basis once from the sample. Check the residual norm at each step.

### M23 · Reorthogonalized one-sided sampling

[`rank_sketch_adaptive_reorthogonalized`](benchmarks/rank_sketch_adaptive.py) · DGEMM, DGEQP3, DORGQR, DNRM2

Project the sample twice against the previous basis and the residual once more against the expanded basis.

### M24 · Balanced two-sided sampling

[`rankutv_blocked_balanced`](benchmarks/rankutv_blocked.py) · DGEMM, DGEQP3, DORGQR, DNRM2

Use pivoted QR for both bases and project the left sample once against the accumulated basis.

### M25 · Reorthogonalized two-sided sampling

[`rankutv_blocked_reorthogonalized`](benchmarks/rankutv_blocked.py) · DGEMM, DGEQP3, DORGQR, DNRM2

Repeat the left-sample projection on the old basis and correct the residual using the expanded basis.

## Modules and responsibilities

Each link points to the actual module. Running analysis modules directly may create or replace derived outputs. Use the ordered analysis launcher in the README.

### benchmarks

- [`campaign_workbook.py`](benchmarks/campaign_workbook.py) Stream the SQLite measurement log to Excel. Split large sheets and keep per-matrix and per-call summaries separate.
- [`campaign_gui.py`](benchmarks/campaign_gui.py) Configure campaign stages in Tk. Submit plans to the background runner and poll progress from the GUI thread.
- [`run_campaign.py`](benchmarks/run_campaign.py) Coordinate restartable benchmarks. A spawned worker measures estimators, while the parent owns the database and checkpoint policy.
- [`rank_comparison_gui.py`](benchmarks/rank_comparison_gui.py) Provide an interactive comparison and a separate entry point to the long campaign form. GUI defaults differ from the article plan.
- [`compare_methods.py`](benchmarks/compare_methods.py) Load the external LUP implementation and provide a standalone CSV comparison for exploratory use.
- [`matrix_experiment.py`](benchmarks/matrix_experiment.py) Register the 25 estimators and generate trials. The historical workbook experiment has independent defaults.
- [`test_matrices.py`](benchmarks/test_matrices.py) Construct real dense test matrices from a family name, dimensions, prescribed rank and caller-supplied random generator.
- [`rank_elimination.py`](benchmarks/rank_elimination.py) Eliminate one pivot at a time in a private wide residual. The caller supplies a tolerance fixed from the initial matrix.
- [`rank_gelsy.py`](benchmarks/rank_gelsy.py) Effective rank. DGELSY for real double-precision matrices.
- [`rank_gram_pstrf.py`](benchmarks/rank_gram_pstrf.py) Pivoted Gram factorization. DSYRK, DPSTRF for real double-precision matrices.
- [`rank_kernels.py`](benchmarks/rank_kernels.py) Provide shared double-precision QR kernels, cached workspace sizes and thread-local scratch storage.
- [`rank_projected.py`](benchmarks/rank_projected.py) Re-export the six sampling functions so callers can choose a variant before starting their clock.
- [`rank_sketch_adaptive.py`](benchmarks/rank_sketch_adaptive.py) Unilateral sampling. DGEMM, DGEQRF, DORGQR for real double-precision matrices.
- [`rank_variants.py`](benchmarks/rank_variants.py) Append M16 through M25 in the order used by the stored plans. Keep Spanish labels stable across checkpoints.
- [`ranklu_adaptive.py`](benchmarks/ranklu_adaptive.py) LU with rook fallback. DGETRF, DSWAP, DGER for real double-precision matrices.
- [`ranklu_blocked.py`](benchmarks/ranklu_blocked.py) Norm-selected panels. DGETRF, DSWAP, DTRSM, DGEMM for real double-precision matrices.
- [`ranklu_complete.py`](benchmarks/ranklu_complete.py) Complete elimination. DSWAP, DGER for real double-precision matrices.
- [`ranklu_getrf_accelerated.py`](benchmarks/ranklu_getrf_accelerated.py) RankLU accelerated. GETRF for real double-precision matrices.
- [`ranklu_getrf_preordered.py`](benchmarks/ranklu_getrf_preordered.py) Norm-ordered LU. DGETRF for real double-precision matrices.
- [`ranklu_multistart.py`](benchmarks/ranklu_multistart.py) Multistart LU. DGETRF for real double-precision matrices.
- [`ranklu_randomized.py`](benchmarks/ranklu_randomized.py) Gaussian mixing and LU. DGEMM, DGETRF for real double-precision matrices.
- [`ranklu_rook.py`](benchmarks/ranklu_rook.py) Rook elimination. DSWAP, DGER for real double-precision matrices.
- [`rankqr_geqp3rk.py`](benchmarks/rankqr_geqp3rk.py) Bind the LP64 DGEQP3RK entry point from the SciPy wheel. Do not use this ABI with ILP64 integer arguments.
- [`rankqr_lapack.py`](benchmarks/rankqr_lapack.py) Pivoted QR. DGEQP3 for real double-precision matrices.
- [`rankutv_blocked.py`](benchmarks/rankutv_blocked.py) Bilateral sampling. DGEMM, DGEQRF, DORGQR for real double-precision matrices.
- [`test_campaign.py`](benchmarks/test_campaign.py) Test persistence, timing failures, cancellation and workbook export with small temporary campaigns.
- [`test_optimizations.py`](benchmarks/test_optimizations.py) Check rank recovery, input preservation and reuse of work arrays on small matrices.

### benchmarks/additional_tests

- [`additional_runner.py`](benchmarks/additional_tests/additional_runner.py) Run the two additional studies. Commit all methods and repetitions for one case and session together.
- [`experiment_design.py`](benchmarks/additional_tests/experiment_design.py) Define time and reliability designs, deterministic case identities and independent spectral diagnostics.
- [`additional_report.py`](benchmarks/additional_tests/additional_report.py) Export additional experiments to Excel, keeping sessions, spectral layouts and scales separate.
- [`run_additional_tests.py`](benchmarks/additional_tests/run_additional_tests.py) Launch the additional study from Tk or the command line using the active Python environment.
- [`smoke_tests.py`](benchmarks/additional_tests/smoke_tests.py) Exercise the additional design with temporary databases, simulated interruptions and small real worker calls.

### analysis

- [`analyze_additional_tests.py`](analysis/analyze_additional_tests.py) Audit the additional SQLite data against the exported workbook and compute ideal and spectral agreement separately.
- [`run_analysis.py`](analysis/run_analysis.py) Run the article analyses in separate processes using the active interpreter.
- [`plot_main_results.py`](analysis/plot_main_results.py) Render the main confirmation plots from audited summaries. Convert stored method IDs only when labeling the plots.
- [`plot_additional_results.py`](analysis/plot_additional_results.py) Bootstrap matched sessions and render timing, spectral agreement and scale-sensitivity plots.
- [`plot_scalability.py`](analysis/plot_scalability.py) Plot scalability results by shape and rank fraction, keeping absolute times separate from relative speed.
- [`plot_comparisons.py`](analysis/plot_comparisons.py) Render paired variant contrasts and leave-one-family-out sensitivity for the pairs specified in the article.
- [`extract_measurements.py`](analysis/extract_measurements.py) Extract all 25 methods from one fresh run and audit their common case set.  The replication plan uses the current Python LUP adapter directly. Column 13 (zero based) contains M2, while column 14 is the NumPy denominator. Never fill a missing measurement, silently drop a failed method or rescale a time.
- [`method_labels.py`](analysis/method_labels.py) Translate database IDs into manuscript IDs and share plot styles. Never reapply this mapping to manuscript IDs.
- [`summarize_methods.py`](analysis/summarize_methods.py) Compute paired stage statistics. Use a shared bootstrap sample for all methods within each configuration.
- [`compare_variants.py`](analysis/compare_variants.py) Compare nine fixed base and variant pairs. Reweight retained families after each leave-one-family-out omission.
- [`validate_main_results.py`](analysis/validate_main_results.py) Recompute ideal recovery and elapsed time and report the four selection rules.
- [`validate_additional_results.py`](analysis/validate_additional_results.py) Check the completeness of supplemental measurements without assuming the published winners.

### external_lup

- [`LUP_rank.py`](external_lup/LUP_rank.py) Upstream external control, reproduced under the accompanying MIT license.

### Publication figure scripts

The dedicated `figure_scripts` subdirectory contains two source files used by the analysis launcher. Keep them in the checkout.

- [plot_family_recovery.py](analysis/figure_scripts/plot_family_recovery.py) truncates percentages to one decimal while reserving 0 and 100 for exact endpoints.
- [plot_pareto.py](analysis/figure_scripts/plot_pareto.py) recomputes the nondominated candidates and labels all methods. The label offsets are tuned for the original measurements. Inspect possible overlaps after a new run.

## Operational boundaries

- The root verify.py exercises all methods, both orientations, plan counts, worker processes and workbook export in a temporary directory.
- The campaign worker resolves the callable, prepares the input and runs any required warm-ups before starting the clock. The rank is checked across repetitions before analysis.
- SQLite is the checkpoint. Report failed observations rather than converting them to zero ranks or zero times.
- The interface, internal experiment identifiers and some figure labels remain in Spanish. The standalone GUI, CSV and historical ten-matrix examples use different defaults.
- The QR workspace cache stores sizes by shape. Gram, GELSY and GEQP3RK reuse private scratch arrays by thread. M6 and M7 use shape-specific seeded objects. Sampling methods create their own streams per call.
- The supplemental study generates scaled copies from a common base. It obtains spectral diagnostics outside the timer. Group by base, method and session before comparing observations.
