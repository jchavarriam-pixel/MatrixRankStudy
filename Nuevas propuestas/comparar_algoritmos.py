"""Load the external LUP implementation and provide a standalone CSV comparison for exploratory use."""

from __future__ import annotations

import argparse
from functools import lru_cache
import csv
import importlib.util
import statistics
import sys
import time
import types
from pathlib import Path


import numpy as np


# Keep this key independent of the availability of the optional extension.
EXTERNAL_LUP_NAME = "LUP_otro_articulo"
EXTERNAL_LUP_LEGACY_NAMES = frozenset({
    EXTERNAL_LUP_NAME,
    "LUP_otro_articulo_Cython",
    "LUP_otro_articulo_Python",
})

from rank_variants import extra_methods
from rank_gelsy import rank_gelsy
from rank_gram_pstrf import rank_gram_pstrf
from rank_sketch_adaptive import rank_sketch_adaptive
from rankqr_geqp3rk import rankqr_geqp3rk
from rankutv_blocked import rankutv_blocked
from ranklu_adaptive import ranklu_adaptive as optimized_ranklu_adaptive
from ranklu_complete import ranklu_complete as optimized_ranklu_complete
from ranklu_getrf_acelerada import ranklu_acelerada as optimized_ranklu_acelerada
from ranklu_getrf_preordered import ranklu_preordered as optimized_ranklu_preordered
from ranklu_multistart import ranklu_multistart as optimized_ranklu_multistart
from ranklu_randomized import ranklu_randomized as optimized_ranklu_randomized
from ranklu_rook import ranklu_rook as optimized_ranklu_rook
from rankqr_lapack import rankqr_lapack as optimized_rankqr_lapack

from matrices_literatura import (
    FAMILIES,
    RANK_PARAMETER_FAMILIES,
    SOURCES,
    build_literature_matrix,
)


ranklu_acelerada = optimized_ranklu_acelerada
ranklu_preordered = optimized_ranklu_preordered
ranklu_rook = optimized_ranklu_rook
ranklu_complete = optimized_ranklu_complete
ranklu_adaptive = optimized_ranklu_adaptive
ranklu_multistart = optimized_ranklu_multistart
ranklu_randomized = optimized_ranklu_randomized
rankqr_lapack = optimized_rankqr_lapack


def _sort_rows_loop_python(scores, U, threshold, adder):
    """Compute row pivot positions for the external LUP ordering step."""
    columns = U.shape[1]
    size = min(U.shape)
    zero_rows = 0
    minimum = columns + adder

    for i in range(size):
        j = i
        while -threshold <= U[i, j] <= threshold:
            if j == columns - 1:
                j += 1
                zero_rows += 1
                break
            j += 1
        j += adder
        minimum = min(minimum, j)
        scores[i] = j
    return zero_rows, minimum


def _merge_sorted_python(scores1, scores2, output_scores,
                         order1, order2, output_order):
    """Merge two sorted index sequences into the caller-owned output arrays."""
    i = j = 0
    for k in range(len(output_order)):
        if j == len(order2) or (i < len(order1) and scores1[i] <= scores2[j]):
            output_scores[k], output_order[k] = scores1[i], order1[i]
            i += 1
        else:
            output_scores[k], output_order[k] = scores2[j], order2[j]
            j += 1


@lru_cache(maxsize=1)
def load_other_article_algorithm():
    """Import upstream LUP. Supply Python helpers if the optional compiled extension is absent."""
    source_dir = Path(__file__).resolve().parent.parent / "Programa De otro artículo"
    source_file = source_dir / "LUP_rank.py"
    sys.path.insert(0, str(source_dir))

    try:
        spec = importlib.util.spec_from_file_location("other_article_lup", source_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.rank_revealing_LUP, EXTERNAL_LUP_NAME
    except ModuleNotFoundError as error:
        if error.name != "LUP_cythons":
            raise

    shim = types.ModuleType("LUP_cythons")
    shim.sort_rows_loop = _sort_rows_loop_python
    shim.merge_sorted = _merge_sorted_python
    sys.modules["LUP_cythons"] = shim
    spec = importlib.util.spec_from_file_location("other_article_lup", source_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.rank_revealing_LUP, EXTERNAL_LUP_NAME


def parse_shapes(text):
    """Parse a list of matrix dimensions while preserving the requested order."""
    return [tuple(map(int, item.lower().split("x"))) for item in text.split(",")]


def print_table(rows):
    """Print the human-readable comparison table."""
    headings = ("method", "family", "shape", "ref_rank", "mean_s", "success_%")
    widths = {name: len(name) for name in headings}
    printable = []

    for row in rows:
        values = {
            "method": row["method"],
            "family": row["family"],
            "shape": f'{row["rows"]}x{row["columns"]}',
            "ref_rank": row["reference_ranks"],
            "mean_s": row["mean_seconds"],
            "success_%": row["success_rate_percent"],
        }
        printable.append(values)
        for name, value in values.items():
            widths[name] = max(widths[name], len(value))

    print("  ".join(name.ljust(widths[name]) for name in headings))
    print("  ".join("-" * widths[name] for name in headings))
    for values in printable:
        print("  ".join(values[name].ljust(widths[name]) for name in headings))


def run_benchmark(args):
    """Measure the selected functions on common random inputs and record results."""
    other_function, other_name = load_other_article_algorithm()
    methods = {
        "NumPy_matrix_rank": ("rank", lambda A: int(np.linalg.matrix_rank(A))),
        "RankLU_acelerada_GETRF": ("rank", optimized_ranklu_acelerada),
        "RankLU_preordered": ("rank", optimized_ranklu_preordered),
        "RankLU_adaptive": ("rank", optimized_ranklu_adaptive),
        "RankLU_multistart": ("rank", optimized_ranklu_multistart),
        "RankLU_randomized": ("rank", optimized_ranklu_randomized),
        "RankLU_rook_BLAS": ("rank", optimized_ranklu_rook),
        "RankLU_complete_BLAS": ("rank", optimized_ranklu_complete),
        "RankQR_GEQP3": ("rank", optimized_rankqr_lapack),
        "RankQR_GEQP3RK_BLAS3": ("rank", rankqr_geqp3rk),
        "Rank_DGELSY": ("rank", rank_gelsy),
        "RankSketch_adaptativo_BLAS3": ("rank", rank_sketch_adaptive),
        "RankGram_SYRK_DPSTRF": ("rank", rank_gram_pstrf),
        "RankUTV_bloques_BLAS3": ("rank", rankutv_blocked),
        other_name: ("rank", other_function),
    }
    methods.update({name: ("rank", func) for name, _, func in extra_methods()})
    shapes = parse_shapes(args.shapes)
    fractions = [float(value) for value in args.rank_fractions.split(",")]
    families = [item.strip() for item in args.families.split(",") if item.strip()]
    unknown = sorted(set(families) - set(FAMILIES))
    if unknown:
        raise ValueError(f"Familias desconocidas: {', '.join(unknown)}")
    rng = np.random.default_rng(args.seed)
    results = []

    for rows, columns in shapes:
        for family in families:
            family_fractions = fractions if family in RANK_PARAMETER_FAMILIES else (1.0,)
            for fraction in family_fractions:
                requested_rank = max(1, min(min(rows, columns),
                                            round(fraction * min(rows, columns))))
                matrices = [
                    build_literature_matrix(
                        family, rows, columns, requested_rank, rng
                    )
                    for _ in range(args.repeats)
                ]
                reference_ranks = [int(np.linalg.matrix_rank(A)) for A in matrices]

                for name, (result_kind, function) in methods.items():
                    times = []
                    ranks = []
                    error = ""

                    try:
                        for _ in range(args.warmup):
                            function(matrices[0])
                        for repetition, A in enumerate(matrices):
                            start = time.perf_counter()
                            output = function(A)
                            times.append(time.perf_counter() - start)
                            ranks.append(int(output))
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"

                    successes = sum(rank == reference for rank, reference
                                    in zip(ranks, reference_ranks))
                    results.append({
                        "method": name,
                        "result_kind": result_kind,
                        "family": family,
                        "literature_source": SOURCES[family],
                        "rows": str(rows),
                        "columns": str(columns),
                        "requested_rank": str(requested_rank),
                        "reference_ranks": ";".join(map(str, reference_ranks)),
                        "repetitions": str(len(times)),
                        "mean_seconds": f"{statistics.mean(times):.9f}" if times else "",
                        "std_seconds": f"{statistics.pstdev(times):.9f}" if times else "",
                        "min_seconds": f"{min(times):.9f}" if times else "",
                        "max_seconds": f"{max(times):.9f}" if times else "",
                        "success_rate_percent": f"{100 * successes / len(ranks):.2f}" if ranks else "",
                        "computed_ranks": ";".join(map(str, ranks)),
                        "error": error,
                    })

    reference_times = {}
    for row in results:
        key = (row["family"], row["rows"], row["columns"], row["requested_rank"])
        if row["method"] == "NumPy_matrix_rank" and row["mean_seconds"]:
            reference_times[key] = float(row["mean_seconds"])
    for row in results:
        key = (row["family"], row["rows"], row["columns"], row["requested_rank"])
        mean = float(row["mean_seconds"]) if row["mean_seconds"] else 0.0
        baseline = reference_times.get(key, 0.0)
        row["speedup_vs_matrix_rank"] = (
            f"{baseline / mean:.3f}" if mean and baseline else ""
        )

    return results


def summarize_results(rows):
    """Summarize benchmark outcomes by configuration and method."""
    summary = []
    for method in dict.fromkeys(row["method"] for row in rows):
        group = [row for row in rows if row["method"] == method]
        times = [float(row["mean_seconds"]) for row in group if row["mean_seconds"]]
        speedups = [float(row["speedup_vs_matrix_rank"]) for row in group
                    if row["speedup_vs_matrix_rank"]]
        correct = total = 0
        for row in group:
            computed = [int(x) for x in row["computed_ranks"].split(";") if x]
            reference = [int(x) for x in row["reference_ranks"].split(";") if x]
            correct += sum(a == b for a, b in zip(computed, reference))
            total += len(computed)
        summary.append({
            "method": method,
            "result_kind": group[0]["result_kind"],
            "test_configurations": str(len(group)),
            "configurations_with_error": str(sum(bool(row["error"]) for row in group)),
            "median_seconds": f"{statistics.median(times):.9f}" if times else "",
            "mean_seconds_across_configurations": (
                f"{statistics.mean(times):.9f}" if times else ""
            ),
            "median_speedup_vs_matrix_rank": (
                f"{statistics.median(speedups):.3f}" if speedups else ""
            ),
            "rank_accuracy_percent": f"{100 * correct / total:.2f}" if total else "",
        })
    return summary


def main():
    """Parse the requested operation and dispatch it outside the timed region."""
    parser = argparse.ArgumentParser(
        description="Compara métodos de rango sobre matrices de la literatura"
    )
    parser.add_argument("--shapes", default="64x64,64x192,192x64")
    parser.add_argument("--rank-fractions", default="0.5,1.0")
    parser.add_argument("--families", default=",".join(FAMILIES),
                        help="Lista separada por comas. Opciones: " + ",".join(FAMILIES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--quiet", action="store_true",
                        help="Escribe el CSV sin imprimir la tabla completa")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("resultados_comparacion.csv"))
    args = parser.parse_args()

    results = run_benchmark(args)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    summary_path = args.output.with_name(args.output.stem + "_resumen.csv")
    summary = summarize_results(results)
    with summary_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    if not args.quiet:
        print_table(results)
    print(f"\nCSV: {args.output.resolve()}")
    print(f"Resumen: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
