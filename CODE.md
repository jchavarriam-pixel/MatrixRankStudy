# Source guide

The Python entry points retain the folder layout of the experiment. This guide uses paper IDs. Inputs are nonempty, finite, real float64 matrices. Each estimator returns a single integer. Work arrays may be overwritten inside a method. Data generation and external copies are outside the measured kernel.

## Estimators

Use the registry in experimento_10_matrices.py to load M2 with its Python helpers. For the other implementations the links identify the defining modules. The M1 link points to its NumPy adapter.

### M1 · NumPy SVD

[`numpy.linalg.matrix_rank`](Nuevas%20propuestas/experimento_10_matrices.py) · numpy.linalg.matrix_rank

Use the default singular-value threshold. This is the practical baseline for all speed ratios.

### M2 · External LUP

[`rank_revealing_LUP`](Programa%20De%20otro%20art%C3%ADculo/LUP_rank.py) · scipy.linalg.lu

Normalize the tall input, factor with LU and resolve conflicting row pivots using the Python helpers.

### M3 · RankLU accelerated

[`ranklu_acelerada`](Nuevas%20propuestas/ranklu_getrf_acelerada.py) · GETRF

Count compact LU diagonal entries above the fixed absolute threshold 1e-7. This timing control can miss off-diagonal pivots.

### M4 · Norm-ordered LU

[`ranklu_preordered`](Nuevas%20propuestas/ranklu_getrf_preordered.py) · DGETRF

Sort columns by decreasing squared norm and save the input scale before overwriting the matrix.

### M5 · LU with rook fallback

[`ranklu_adaptive`](Nuevas%20propuestas/ranklu_adaptive.py) · DGETRF, DSWAP, DGER

Accept a full LU count or restore the input and restart with rook elimination.

### M6 · Multistart LU

[`ranklu_multistart`](Nuevas%20propuestas/ranklu_multistart.py) · DGETRF

Retain the largest count over original, norm-sorted and seeded column orders. Stop at full rank.

### M7 · Gaussian mixing and LU

[`ranklu_randomized`](Nuevas%20propuestas/ranklu_randomized.py) · DGEMM, DGETRF

Mix the wide matrix with a cached Gaussian map and threshold the square LU using the original maximum dimension.

### M8 · Rook elimination

[`ranklu_rook`](Nuevas%20propuestas/ranklu_rook.py) · DSWAP, DGER

Alternate column and row maxima. Check the global maximum before stopping on a small pivot.

### M9 · Complete elimination

[`ranklu_complete`](Nuevas%20propuestas/ranklu_complete.py) · DSWAP, DGER

Find the global absolute maximum at every step and update the shrinking residual.

### M10 · Pivoted QR

[`rankqr_lapack`](Nuevas%20propuestas/rankqr_lapack.py) · DGEQP3

Count significant diagonal entries of the compact R factor without forming Q.

### M11 · Truncated QR

[`rankqr_geqp3rk`](Nuevas%20propuestas/rankqr_geqp3rk.py) · DGEQP3RK

Read the stopping rank K from the LP64 LAPACK routine with relative tolerance q times machine epsilon.

### M12 · Effective rank

[`rank_gelsy`](Nuevas%20propuestas/rank_gelsy.py) · DGELSY

Obtain the effective rank from the least-squares driver using one zero right-hand side.

### M13 · Unilateral sampling

[`rank_sketch_adaptive`](Nuevas%20propuestas/rank_sketch_adaptive.py) · DGEMM, DGEQRF, DORGQR

Project a Gaussian sample with seed 0, retain a QR prefix and stop on a short block.

### M14 · Pivoted Gram factorization

[`rank_gram_pstrf`](Nuevas%20propuestas/rank_gram_pstrf.py) · DSYRK, DPSTRF

Form the upper triangle of the smaller Gram matrix and read the rank returned by pivoted Cholesky.

### M15 · Bilateral sampling

[`rankutv_blocked`](Nuevas%20propuestas/rankutv_blocked.py) · DGEMM, DGEQRF, DORGQR

Build a right basis from a transposed product with seed 1 before sampling the left range.

### M16 · Gaussian LU with QR

[`ranklu_randomized_qr`](Nuevas%20propuestas/ranklu_randomized.py) · DGEMM, DGETRF, DGEQP3

Accept M7 only at full rank. Otherwise apply M10 to the original input.

### M17 · Multistart with QR

[`ranklu_multistart_qr`](Nuevas%20propuestas/ranklu_multistart.py) · DGETRF, DGEQP3

Use M6 as a full-rank screen and replace deficient counts with M10 on the original matrix.

### M18 · Norm-selected panels

[`ranklu_blocked`](Nuevas%20propuestas/ranklu_blocked.py) · DGETRF, DSWAP, DTRSM, DGEMM

Partition the strongest columns into a panel. Use complete elimination on the unfactored residual if the panel is deficient.

### M19 · QR-selected panels

[`ranklu_blocked_qr`](Nuevas%20propuestas/ranklu_blocked.py) · DGEQP3, DGETRF, DSWAP, DTRSM, DGEMM

Use a pivoted QR permutation for panel selection, then apply the same LU panel update as M18.

### M20 · LU with complete fallback

[`ranklu_adaptive_complete`](Nuevas%20propuestas/ranklu_adaptive.py) · DGETRF, DSWAP, DGER

Return the full GETRF count or restore the input before applying complete elimination.

### M21 · Gram with QR

[`rank_gram_qr`](Nuevas%20propuestas/rank_gram_pstrf.py) · DSYRK, DPSTRF, DGEQP3

Accept M14 at full rank only. Recompute on the original matrix with M10 otherwise.

### M22 · Unilateral residual test

[`rank_sketch_adaptive_balanced`](Nuevas%20propuestas/rank_sketch_adaptive.py) · DGEMM, DGEQP3, DORGQR, DNRM2

Use pivoted QR and remove the existing basis once from the sample. Check the residual norm at each step.

### M23 · Unilateral reorthogonalization

[`rank_sketch_adaptive_reorthogonalized`](Nuevas%20propuestas/rank_sketch_adaptive.py) · DGEMM, DGEQP3, DORGQR, DNRM2

Project the sample twice against the previous basis and the residual once more against the expanded basis.

### M24 · Bilateral residual test

[`rankutv_blocked_balanced`](Nuevas%20propuestas/rankutv_blocked.py) · DGEMM, DGEQP3, DORGQR, DNRM2

Use pivoted QR for both bases and project the left sample once against the accumulated basis.

### M25 · Bilateral reorthogonalization

[`rankutv_blocked_reorthogonalized`](Nuevas%20propuestas/rankutv_blocked.py) · DGEMM, DGEQP3, DORGQR, DNRM2

Repeat the left-sample projection on the old basis and correct the residual using the expanded basis.

## Modules and responsibilities

Each link points to the actual module. Running analysis modules directly may create or replace derived outputs. Use the ordered analysis launcher in the README.

### Nuevas propuestas

- [`campana_excel.py`](Nuevas%20propuestas/campana_excel.py) Stream the SQLite measurement log to Excel. Split large sheets and keep per-matrix and per-call summaries separate.
- [`campana_formulario.py`](Nuevas%20propuestas/campana_formulario.py) Configure campaign stages in Tk. Submit plans to the background runner and poll progress from the GUI thread.
- [`campana_nocturna.py`](Nuevas%20propuestas/campana_nocturna.py) Coordinate restartable benchmarks. A spawned worker measures estimators, while the parent owns the database and checkpoint policy.
- [`comparador_rango_interfaz.py`](Nuevas%20propuestas/comparador_rango_interfaz.py) Provide an interactive comparison and a separate entry point to the long campaign form. GUI defaults differ from the article plan.
- [`comparar_algoritmos.py`](Nuevas%20propuestas/comparar_algoritmos.py) Load the external LUP implementation and provide a standalone CSV comparison for exploratory use.
- [`experimento_10_matrices.py`](Nuevas%20propuestas/experimento_10_matrices.py) Register the 25 estimators and generate trials. The historical workbook experiment has independent defaults.
- [`matrices_literatura.py`](Nuevas%20propuestas/matrices_literatura.py) Construct real dense test matrices from a family name, dimensions, prescribed rank and caller-supplied random generator.
- [`rank_elimination.py`](Nuevas%20propuestas/rank_elimination.py) Eliminate one pivot at a time in a private wide residual. The caller supplies a tolerance fixed from the initial matrix.
- [`rank_gelsy.py`](Nuevas%20propuestas/rank_gelsy.py) Effective rank. DGELSY for real double-precision matrices.
- [`rank_gram_pstrf.py`](Nuevas%20propuestas/rank_gram_pstrf.py) Pivoted Gram factorization. DSYRK, DPSTRF for real double-precision matrices.
- [`rank_kernels.py`](Nuevas%20propuestas/rank_kernels.py) Provide shared double-precision QR kernels, cached workspace sizes and thread-local scratch storage.
- [`rank_projected.py`](Nuevas%20propuestas/rank_projected.py) Re-export the six sampling functions so callers can choose a variant before starting their clock.
- [`rank_sketch_adaptive.py`](Nuevas%20propuestas/rank_sketch_adaptive.py) Unilateral sampling. DGEMM, DGEQRF, DORGQR for real double-precision matrices.
- [`rank_variants.py`](Nuevas%20propuestas/rank_variants.py) Append M16 through M25 in the order used by the stored plans. Keep Spanish labels stable across checkpoints.
- [`ranklu_adaptive.py`](Nuevas%20propuestas/ranklu_adaptive.py) LU with rook fallback. DGETRF, DSWAP, DGER for real double-precision matrices.
- [`ranklu_blocked.py`](Nuevas%20propuestas/ranklu_blocked.py) Norm-selected panels. DGETRF, DSWAP, DTRSM, DGEMM for real double-precision matrices.
- [`ranklu_complete.py`](Nuevas%20propuestas/ranklu_complete.py) Complete elimination. DSWAP, DGER for real double-precision matrices.
- [`ranklu_getrf_acelerada.py`](Nuevas%20propuestas/ranklu_getrf_acelerada.py) RankLU accelerated. GETRF for real double-precision matrices.
- [`ranklu_getrf_preordered.py`](Nuevas%20propuestas/ranklu_getrf_preordered.py) Norm-ordered LU. DGETRF for real double-precision matrices.
- [`ranklu_multistart.py`](Nuevas%20propuestas/ranklu_multistart.py) Multistart LU. DGETRF for real double-precision matrices.
- [`ranklu_randomized.py`](Nuevas%20propuestas/ranklu_randomized.py) Gaussian mixing and LU. DGEMM, DGETRF for real double-precision matrices.
- [`ranklu_rook.py`](Nuevas%20propuestas/ranklu_rook.py) Rook elimination. DSWAP, DGER for real double-precision matrices.
- [`rankqr_geqp3rk.py`](Nuevas%20propuestas/rankqr_geqp3rk.py) Bind the LP64 DGEQP3RK entry point from the SciPy wheel. Do not use this ABI with ILP64 integer arguments.
- [`rankqr_lapack.py`](Nuevas%20propuestas/rankqr_lapack.py) Pivoted QR. DGEQP3 for real double-precision matrices.
- [`rankutv_blocked.py`](Nuevas%20propuestas/rankutv_blocked.py) Bilateral sampling. DGEMM, DGEQRF, DORGQR for real double-precision matrices.
- [`test_campana.py`](Nuevas%20propuestas/test_campana.py) Test persistence, timing failures, cancellation and workbook export with small temporary campaigns.
- [`test_optimizaciones.py`](Nuevas%20propuestas/test_optimizaciones.py) Check rank recovery, input preservation and reuse of work arrays on small matrices.

### Nuevas propuestas/Confirmacion adicional

- [`corrida.py`](Nuevas%20propuestas/Confirmacion%20adicional/corrida.py) Run the two additional studies. Commit all methods and repetitions for one case and session together.
- [`diseno.py`](Nuevas%20propuestas/Confirmacion%20adicional/diseno.py) Define time and reliability designs, deterministic case identities and independent spectral diagnostics.
- [`informe.py`](Nuevas%20propuestas/Confirmacion%20adicional/informe.py) Export additional experiments to Excel, keeping sessions, spectral layouts and scales separate.
- [`iniciar_confirmacion.py`](Nuevas%20propuestas/Confirmacion%20adicional/iniciar_confirmacion.py) Launch the additional study from Tk or the command line using the active Python environment.
- [`pruebas_rapidas.py`](Nuevas%20propuestas/Confirmacion%20adicional/pruebas_rapidas.py) Exercise the additional design with temporary databases, simulated interruptions and small real worker calls.

### nuevo artículo del rango

- [`analizar_confirmacion_adicional.py`](nuevo%20art%C3%ADculo%20del%20rango/analizar_confirmacion_adicional.py) Audit the additional SQLite data against the exported workbook and compute ideal and spectral agreement separately.
- [`ejecutar_analisis_estable.py`](nuevo%20art%C3%ADculo%20del%20rango/ejecutar_analisis_estable.py) Run the article analyses in separate processes using the active interpreter.
- [`figuras_campana_actual.py`](nuevo%20art%C3%ADculo%20del%20rango/figuras_campana_actual.py) Render the main confirmation plots from audited summaries. Convert stored method IDs only when labeling the plots.
- [`figuras_confirmacion_adicional.py`](nuevo%20art%C3%ADculo%20del%20rango/figuras_confirmacion_adicional.py) Bootstrap matched sessions and render timing, spectral agreement and scale-sensitivity plots.
- [`figuras_escalabilidad.py`](nuevo%20art%C3%ADculo%20del%20rango/figuras_escalabilidad.py) Plot scalability results by shape and rank fraction, keeping absolute times separate from relative speed.
- [`figuras_revision_adicionales.py`](nuevo%20art%C3%ADculo%20del%20rango/figuras_revision_adicionales.py) Render paired variant contrasts and leave-one-family-out sensitivity for the pairs specified in the article.
- [`integrar_lup_resultados.py`](nuevo%20art%C3%ADculo%20del%20rango/integrar_lup_resultados.py) Extract all 25 methods from one fresh run and audit their common case set.  The replication plan uses the current Python LUP adapter directly. Column 13 (zero based) contains M2, while column 14 is the NumPy denominator. Never fill a missing measurement, silently drop a failed method or rescale a time.
- [`nomenclatura_articulo.py`](nuevo%20art%C3%ADculo%20del%20rango/nomenclatura_articulo.py) Translate database IDs into manuscript IDs and share plot styles. Never reapply this mapping to manuscript IDs.
- [`resumir_25_metodos.py`](nuevo%20art%C3%ADculo%20del%20rango/resumir_25_metodos.py) Compute paired stage statistics. Use a shared bootstrap sample for all methods within each configuration.
- [`revisar_comparaciones.py`](nuevo%20art%C3%ADculo%20del%20rango/revisar_comparaciones.py) Compare nine fixed base and variant pairs. Reweight retained families after each leave-one-family-out omission.
- [`validar_25_metodos.py`](nuevo%20art%C3%ADculo%20del%20rango/validar_25_metodos.py) Recompute ideal recovery and elapsed time and report the four selection rules.
- [`validar_confirmacion_adicional.py`](nuevo%20art%C3%ADculo%20del%20rango/validar_confirmacion_adicional.py) Check the completeness of supplemental measurements without assuming the published winners.

### Programa De otro artículo

- [`LUP_rank.py`](Programa%20De%20otro%20art%C3%ADculo/LUP_rank.py) Upstream external control, reproduced under the accompanying MIT license.

### Publication figure scripts

The original `tmp` subdirectory contains two source files used by the analysis launcher. Keep them in the checkout.

- [figura1_un_decimal.py](nuevo%20art%C3%ADculo%20del%20rango/tmp/figura1_un_decimal.py) truncates percentages to one decimal while reserving 0 and 100 for exact endpoints.
- [figura_pareto_etiquetas.py](nuevo%20art%C3%ADculo%20del%20rango/tmp/figura_pareto_etiquetas.py) recomputes the nondominated candidates and labels all methods. The label offsets are tuned for the original measurements. Inspect possible overlaps after a new run.

## Operational boundaries

- The root verify.py exercises all methods, both orientations, plan counts, worker processes and workbook export in a temporary directory.
- The campaign worker resolves the callable, prepares the input and runs any required warm-ups before starting the clock. The rank is checked across repetitions before analysis.
- SQLite is the checkpoint. Report failed observations rather than converting them to zero ranks or zero times.
- The Spanish interface, labels, database keys and figure text are retained. The standalone GUI, CSV and historical ten-matrix examples use different defaults.
- The QR workspace cache stores sizes by shape. Gram, GELSY and GEQP3RK reuse private scratch arrays by thread. M6 and M7 use shape-specific seeded objects. Sampling methods create their own streams per call.
- The supplemental study generates scaled copies from a common base. It obtains spectral diagnostics outside the timer. Group by base, method and session before comparing observations.
