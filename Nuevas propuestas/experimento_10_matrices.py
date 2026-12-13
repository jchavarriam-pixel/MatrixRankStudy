"""Register the 25 estimators and generate trials. The historical workbook experiment has independent defaults."""

from __future__ import annotations

import argparse
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import CellIsRule, FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

from comparar_algoritmos import load_other_article_algorithm
from rank_variants import extra_methods, VARIANT_INFO, REVISION
from rank_gelsy import rank_gelsy
from rank_gram_pstrf import rank_gram_pstrf
from rank_sketch_adaptive import rank_sketch_adaptive
from ranklu_adaptive import ranklu_adaptive
from ranklu_complete import ranklu_complete
from ranklu_getrf_acelerada import ranklu_acelerada
from ranklu_getrf_preordered import ranklu_preordered
from ranklu_multistart import ranklu_multistart
from ranklu_randomized import ranklu_randomized
from ranklu_rook import ranklu_rook
from rankqr_geqp3rk import rankqr_geqp3rk
from rankqr_lapack import rankqr_lapack
from rankutv_blocked import rankutv_blocked
from matrices_literatura import (
    FAMILIES,
    RANK_PARAMETER_FAMILIES,
    SOURCES,
    build_literature_matrix,
)


DETERMINISTIC_FAMILIES = {
    "hilbert", "lotkin", "kahan", "grcar", "pascal", "vandermonde"
}


def parse_shapes(text):
    """Parse a list of matrix dimensions while preserving the requested order."""
    shapes = []
    for item in text.split(","):
        rows, columns = map(int, item.lower().strip().split("x"))
        if rows < 1 or columns < 1:
            raise ValueError("Las dimensiones deben ser positivas")
        shapes.append((rows, columns))
    return shapes


def expected_rank(family, rows, columns, rank_fraction):
    """Derive the ideal rank from family constraints before floating-point construction."""
    p = min(rows, columns)
    if family in RANK_PARAMETER_FAMILIES:
        return max(1, min(p, round(rank_fraction * p)))
    return p


def make_trial_matrix(family, rows, columns, rank, seed):
    """Construct a trial and randomize deterministic layouts without changing ideal rank."""
    rng = np.random.default_rng(seed)
    A = build_literature_matrix(family, rows, columns, rank, rng)
    if family in DETERMINISTIC_FAMILIES:

        A = A[rng.permutation(rows), :][:, rng.permutation(columns)]
    return np.asarray(A, dtype=np.float64, order="F")


def method_registry():
    """Return display names, result type and callable in database order, not publication order."""
    other_function, other_name = load_other_article_algorithm()
    return [
        ("RankLU acelerada GETRF", "rango", ranklu_acelerada),
        ("RankLU preordenado", "rango", ranklu_preordered),
        ("RankLU adaptativo", "rango", ranklu_adaptive),
        ("RankLU multistart", "rango", ranklu_multistart),
        ("RankLU aleatorizado", "rango", ranklu_randomized),
        ("RankLU rook BLAS", "rango", ranklu_rook),
        ("RankLU completo BLAS", "rango", ranklu_complete),
        ("RankQR GEQP3", "rango", rankqr_lapack),
        ("RankQR GEQP3RK BLAS3", "rango", rankqr_geqp3rk),
        ("Rango DGELSY", "rango", rank_gelsy),
        ("RankSketch adaptativo BLAS3", "rango", rank_sketch_adaptive),
        ("RankGram SYRK DPSTRF", "rango", rank_gram_pstrf),
        ("RankUTV bloques BLAS3", "rango", rankutv_blocked),
        (other_name, "rango", other_function),
        ("NumPy matrix_rank", "rango", lambda A: int(np.linalg.matrix_rank(A))),
    ] + extra_methods()


def run_experiment(args):
    """Generate matched inputs and accumulate ranks and times for the selected methods."""
    methods = method_registry()
    shapes = parse_shapes(args.shapes)
    families = [value.strip() for value in args.families.split(",") if value.strip()]
    unknown = sorted(set(families) - set(FAMILIES))
    if unknown:
        raise ValueError(f"Familias desconocidas: {', '.join(unknown)}")

    seed_rng = np.random.default_rng(args.seed)
    detail = []
    warmed = set()

    for family in families:
        for rows, columns in shapes:
            target = expected_rank(family, rows, columns, args.rank_fraction)
            print(f"{family:22s} {rows}x{columns}: {args.matrices} matrices")
            for matrix_number in range(1, args.matrices + 1):
                matrix_seed = int(seed_rng.integers(0, 2**32 - 1))
                A = make_trial_matrix(
                    family, rows, columns, target, matrix_seed
                )

                for method_name, result_kind, function in methods:
                    error = ""
                    computed_rank = None
                    success = False
                    elapsed = None

                    try:
                        if method_name not in warmed:
                            function(np.array(A, order="F", copy=True))
                            warmed.add(method_name)

                        input_matrix = np.array(A, order="F", copy=True)
                        # Only the estimator call belongs inside this interval.
                        start = time.perf_counter_ns()
                        output = function(input_matrix)
                        elapsed = (time.perf_counter_ns() - start) / 1e9

                        computed_rank = int(output)
                        success = computed_rank == target
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"

                    detail.append({
                        "familia": family,
                        "fuente": SOURCES[family],
                        "filas": rows,
                        "columnas": columns,
                        "forma": f"{rows}x{columns}",
                        "matriz_numero": matrix_number,
                        "semilla_matriz": matrix_seed,
                        "rango_esperado": target,
                        "metodo": method_name,
                        "tipo_resultado": result_kind,
                        "tiempo_segundos": elapsed,
                        "rango_calculado": computed_rank,
                        "error_absoluto_rango": (
                            abs(computed_rank - target)
                            if computed_rank is not None else None
                        ),
                        "acierto": "Sí" if success else "No",
                        "criterio_acierto": (
                            "rango calculado = rango esperado por construcción"
                        ),
                        "error_ejecucion": error,
                    })

    return detail, methods, families, shapes


def aggregate(detail, keys):
    """Group trial records and summarize time and rank recovery."""
    groups = defaultdict(list)
    for row in detail:
        groups[tuple(row[key] for key in keys)].append(row)

    output = []
    for key, rows in groups.items():
        times = [row["tiempo_segundos"] for row in rows
                 if row["tiempo_segundos"] is not None]
        successes = sum(row["acierto"] == "Sí" for row in rows)
        rank_errors = [row["error_absoluto_rango"] for row in rows
                       if row["error_absoluto_rango"] is not None]
        item = dict(zip(keys, key))
        item.update({
            "tipo_resultado": rows[0]["tipo_resultado"],
            "pruebas_programadas": len(rows),
            "pruebas_completadas": len(times),
            "errores_ejecucion": sum(bool(row["error_ejecucion"]) for row in rows),
            "aciertos": successes,
            "fallos": len(rows) - successes,
            "porcentaje_acierto": successes / len(rows),
            "tiempo_total_segundos": sum(times) if times else None,
            "tiempo_promedio_segundos": statistics.mean(times) if times else None,
            "tiempo_mediano_segundos": statistics.median(times) if times else None,
            "desviacion_tiempo_segundos": statistics.pstdev(times) if times else None,
            "tiempo_minimo_segundos": min(times) if times else None,
            "tiempo_maximo_segundos": max(times) if times else None,
            "error_medio_rango": statistics.mean(rank_errors) if rank_errors else None,
        })
        output.append(item)

    return output


def add_speedup(summary, grouping_keys):
    """Compare elapsed times against the matched NumPy reference."""
    baseline = {}
    for row in summary:
        key = tuple(row[name] for name in grouping_keys)
        if row["metodo"] == "NumPy matrix_rank":
            baseline[key] = row["tiempo_mediano_segundos"]
    for row in summary:
        key = tuple(row[name] for name in grouping_keys)
        reference = baseline.get(key)
        value = row["tiempo_mediano_segundos"]
        row["aceleracion_vs_matrix_rank"] = (
            reference / value if reference is not None and value else None
        )


def safe_sheet_title(text):
    """Produce a sheet title compatible with Excel naming limits."""
    return text[:31]


def write_table(ws, start_row, headers, records, table_name):
    """Write a header and a collection of records to a worksheet."""
    for column, header in enumerate(headers, 1):
        ws.cell(start_row, column, header)
    for row_number, record in enumerate(records, start_row + 1):
        for column, header in enumerate(headers, 1):
            ws.cell(row_number, column, record.get(header))
    end_row = start_row + len(records)
    end_column = len(headers)
    table = Table(
        displayName=table_name,
        ref=f"A{start_row}:{get_column_letter(end_column)}{end_row}",
    )
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2", showRowStripes=True, showColumnStripes=False
    )
    ws.add_table(table)
    return end_row


def style_sheet(ws, freeze=None):
    """Apply number formats and legible worksheet layout."""
    ws.sheet_view.showGridLines = False
    if freeze:
        ws.freeze_panes = freeze
    for row in ws.iter_rows():
        for cell in row:
            cell.font = Font(name="Arial", size=10, bold=cell.font.bold,
                             color=cell.font.color)
            cell.alignment = Alignment(vertical="center")
    for column_cells in ws.columns:
        values = [str(cell.value) for cell in column_cells if cell.value is not None]
        width = min(45, max([len(value) for value in values] + [10]) + 2)
        ws.column_dimensions[get_column_letter(column_cells[0].column)].width = width


def write_workbook(path, detail, methods, families, shapes, args):
    """Assemble the detailed report and save it to the requested path."""
    by_case = aggregate(detail, ["metodo", "familia", "forma"])
    add_speedup(by_case, ["familia", "forma"])
    overall = aggregate(detail, ["metodo"])

    matrix_rank_time = next(
        row["tiempo_mediano_segundos"] for row in overall
        if row["metodo"] == "NumPy matrix_rank"
    )
    for row in overall:
        value = row["tiempo_mediano_segundos"]
        row["aceleracion_vs_matrix_rank"] = matrix_rank_time / value if value else None

    workbook = Workbook()
    summary_ws = workbook.active
    summary_ws.title = "Resumen"
    detail_ws = workbook.create_sheet("Por matriz")
    config_ws = workbook.create_sheet("Configuración")
    matrix_ws = workbook.create_sheet("Matrices")
    methods_ws = workbook.create_sheet("Métodos")

    summary_ws["A2"] = (
        f"Rendimiento y aciertos en {args.matrices} matrices por familia"
    )
    summary_ws["A2"].font = Font(name="Arial", size=15, bold=True, color="1F4E78")
    summary_ws["A3"] = (
        "Menor tiempo es mejor. Acierto: rango calculado igual al rango "
        "teórico o fijado por construcción. NumPy matrix_rank se mide como un método más."
    )
    summary_ws["A3"].font = Font(name="Arial", size=10, italic=True, color="595959")
    summary_ws.merge_cells("A3:J3")

    rank_rows = [row for row in overall if row["tipo_resultado"] == "rango"]
    fastest = min(rank_rows, key=lambda row: row["tiempo_mediano_segundos"])
    most_accurate = max(rank_rows, key=lambda row: row["porcentaje_acierto"])
    summary_ws["A4"] = (
        f"Lectura automática: {fastest['metodo']} tuvo la menor mediana "
        f"({fastest['tiempo_mediano_segundos']:.6f} s). "
        f"{most_accurate['metodo']} obtuvo el mayor porcentaje de acierto "
        f"({most_accurate['porcentaje_acierto']:.2%})."
    )
    summary_ws["A4"].font = Font(name="Arial", size=10, bold=True, color="404040")
    summary_ws.merge_cells("A4:P4")

    overall_headers = [
        "metodo", "tipo_resultado", "pruebas_programadas", "pruebas_completadas",
        "errores_ejecucion", "aciertos", "fallos", "porcentaje_acierto",
        "tiempo_total_segundos", "tiempo_promedio_segundos",
        "tiempo_mediano_segundos", "desviacion_tiempo_segundos",
        "tiempo_minimo_segundos", "tiempo_maximo_segundos",
        "error_medio_rango", "aceleracion_vs_matrix_rank",
    ]
    end_overall = write_table(summary_ws, 5, overall_headers, overall, "ResumenGlobal")
    case_start = end_overall + 3
    summary_ws.cell(case_start - 2, 1, (
        "Precaución: Hilbert, Lotkin, Pascal y Vandermonde tienen rango teórico "
        "completo, pero pueden ser numéricamente casi singulares. Un fallo indica "
        "diferencia frente al rango teórico; no demuestra por sí solo un error del método."
    ))
    summary_ws.cell(case_start - 2, 1).font = Font(
        name="Arial", size=10, italic=True, color="9C5700"
    )
    summary_ws.merge_cells(
        start_row=case_start - 2, start_column=1,
        end_row=case_start - 2, end_column=16
    )
    summary_ws.cell(case_start - 1, 1, "Detalle por familia y forma")
    summary_ws.cell(case_start - 1, 1).font = Font(
        name="Arial", size=12, bold=True, color="1F4E78"
    )
    case_headers = ["metodo", "familia", "forma", "tipo_resultado",
                    "pruebas_programadas", "pruebas_completadas", "errores_ejecucion",
                    "aciertos", "fallos", "porcentaje_acierto", "tiempo_total_segundos",
                    "tiempo_promedio_segundos", "tiempo_mediano_segundos",
                    "desviacion_tiempo_segundos", "tiempo_minimo_segundos",
                    "tiempo_maximo_segundos", "error_medio_rango",
                    "aceleracion_vs_matrix_rank"]
    write_table(summary_ws, case_start, case_headers, by_case, "ResumenPorCaso")

    detail_headers = list(detail[0].keys())
    write_table(detail_ws, 1, detail_headers, detail, "ResultadosPorMatriz")

    config_rows = [
        ("Parámetro", "Valor", "Explicación"),
        ("Matrices por familia y forma", args.matrices,
         "Cada método se ejecuta una vez sobre cada una de estas matrices."),
        ("Formas", args.shapes, "Dimensiones m x n separadas por comas."),
        ("Familias", args.families, "Familias incluidas en la corrida."),
        ("Fracción de rango", args.rank_fraction,
         "Solo aplica a gaussian, latms_rank_deficient y column_permuted."),
        ("Semilla maestra", args.seed, "Permite reproducir exactamente las matrices."),
        ("Referencia de rango", "Construcción matemática",
         "El valor correcto no se obtiene de otro método: lo fija el generador."),
        ("Calentamiento", "1 por método",
         "La primera llamada prepara bibliotecas y queda fuera del cronómetro."),
        ("Copia de entrada", "Fuera del cronómetro",
         "Cada método recibe su propia copia Fortran de la misma matriz."),
        ("Porcentaje de acierto", "Aciertos / pruebas programadas",
         "Todos los métodos se comparan con el mismo rango esperado."),
        ("Aceleración vs matrix_rank", "mediana de matrix_rank / mediana del método",
         "Mayor que 1 significa que el método fue más rápido que NumPy matrix_rank."),
        ("NumPy matrix_rank", "Función estándar comparada",
         "Devuelve un entero. NumPy usa SVD internamente en su implementación predeterminada."),
    ]
    for row in config_rows:
        config_ws.append(row)
    config_table = Table(displayName="ConfiguracionExperimento",
                         ref=f"A1:C{len(config_rows)}")
    config_table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2",
                                                 showRowStripes=True)
    config_ws.add_table(config_table)

    matrix_ws.append(("Familia", "Fuente", "Rango esperado", "Variación entre matrices"))
    for family in families:
        matrix_ws.append((
            family,
            SOURCES[family],
            ("fracción configurada de min(m,n)" if family in RANK_PARAMETER_FAMILIES
             else "min(m,n), rango teórico completo"),
            ("Semilla aleatoria del generador" if family not in DETERMINISTIC_FAMILIES
             else "Permutaciones aleatorias de filas y columnas; preservan rango y espectro"),
        ))
    matrix_table = Table(displayName="DefinicionMatrices",
                         ref=f"A1:D{len(families) + 1}")
    matrix_table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2",
                                                 showRowStripes=True)
    matrix_ws.add_table(matrix_table)
    matrix_ws.append(())
    matrix_ws.append(("Fuente primaria", "URL"))
    matrix_ws.append(("Higham, Algorithm 694",
                      "https://doi.org/10.1145/114697.116805"))
    matrix_ws.append(("LAPACK DLATMS",
                      "https://www.netlib.org/lapack/explore-html/da/d00/dlatms_8f_acf63a70fb826c5f5d4353f9c4a24bb48.html"))
    matrix_ws.append(("NumPy matrix_rank",
                      "https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html"))

    method_details = {
        "RankLU acelerada GETRF": ("Base", "LAPACK DGETRF", "Principalmente BLAS 3",
                                  "LU con pivoteo parcial; umbral fijo 1e-7."),
        "RankLU preordenado": ("Propuesta previa", "Normas + DGETRF", "BLAS 1/2 + 3",
                               "Ordena columnas por norma antes de LU."),
        "RankLU adaptativo": ("Propuesta previa", "DGETRF + rook", "BLAS 3 + 2",
                              "Usa rook cuando GETRF detecta deficiencia."),
        "RankLU multistart": ("Propuesta previa", "Tres DGETRF", "Principalmente BLAS 3",
                              "Prueba tres órdenes de columnas."),
        "RankLU aleatorizado": ("Propuesta previa", "DGEMM + DGETRF", "BLAS 3",
                                "Mezcla columnas antes de LU."),
        "RankLU rook BLAS": ("Propuesta previa", "DGER + pivoteo rook", "BLAS 2",
                             "Pivotea filas y columnas en cada paso."),
        "RankLU completo BLAS": ("Propuesta previa", "DGER + pivoteo completo", "BLAS 2",
                                 "Busca el máximo de toda la submatriz."),
        "RankQR GEQP3": ("Referencia LAPACK", "DGEQP3", "BLAS 3",
                         "QR con pivoteo de columnas; factoriza hasta el final."),
        "RankQR GEQP3RK BLAS3": ("Nueva propuesta", "DGEQP3RK", "BLAS 3",
                                 "QR con pivoteo y parada temprana según tolerancia."),
        "Rango DGELSY": ("Nueva propuesta", "DGELSY", "BLAS 3",
                         "LAPACK devuelve el rango de la factorización ortogonal completa."),
        "RankSketch adaptativo BLAS3": ("Nueva propuesta", "DGEMM + DGEQRF/DORGQR", "BLAS 3",
                                        "Extrae el espacio columna en bloques aleatorios."),
        "RankGram SYRK DPSTRF": ("Nueva propuesta", "DSYRK + DPSTRF", "BLAS 3",
                                 "Trabaja con la Gram menor; puede perder precisión al cuadrar condición."),
        "RankUTV bloques BLAS3": ("Nueva propuesta", "DGEMM + DGEQRF/DORGQR", "BLAS 3",
                                  "Versión por bloques inspirada en randUTV."),
        "NumPy matrix_rank": ("Referencia", "numpy.linalg.matrix_rank", "LAPACK/SVD",
                              "Función estándar usada como referencia de tiempo."),
    }
    method_details.update(VARIANT_INFO)
    method_headers = ("Método", "Grupo", "Núcleo", "BLAS dominante", "Descripción")
    method_records = []
    for method_name, _, _ in methods:
        group, core, blas, description = method_details.get(
            method_name,
            ("Otro artículo", "LUP externo", "Mixto",
             "Programa conservado del otro artículo; Cython si está compilado."),
        )
        method_records.append(dict(zip(
            method_headers, (method_name, group, core, blas, description)
        )))
    write_table(methods_ws, 1, method_headers, method_records, "DefinicionMetodos")
    methods_ws.append(())
    methods_ws.append(("Referencia", "URL"))
    methods_ws.append(("LAPACK DGEQP3RK",
                       "https://www.netlib.org/lapack/explore-html/d7/dda/dgeqp3rk_8f.html"))
    methods_ws.append(("LAPACK DGELSY",
                       "https://www.netlib.org/lapack/explore-html/dc/d8b/group__gelsy.html"))
    methods_ws.append(("LAPACK DPSTRF",
                       "https://www.netlib.org/lapack/explore-html/dd/dad/dpstrf_8f.html"))
    methods_ws.append(("randUTV", "https://ora.ox.ac.uk/objects/uuid:df6dd7c3-d915-4021-9169-3cf86c25d776"))

    green_fill = PatternFill("solid", fgColor="E2F0D9")
    red_fill = PatternFill("solid", fgColor="FCE4D6")
    for ws, success_column, first_data_row, last_data_row in (
        (summary_ws, 8, 6, end_overall),
        (detail_ws, detail_headers.index("acierto") + 1, 2, len(detail) + 1),
    ):
        letter = get_column_letter(success_column)
        if ws is summary_ws:
            ws.conditional_formatting.add(
                f"{letter}{first_data_row}:{letter}{last_data_row}",
                CellIsRule(operator="equal", formula=["1"], fill=green_fill),
            )
            ws.conditional_formatting.add(
                f"{letter}{first_data_row}:{letter}{last_data_row}",
                CellIsRule(operator="lessThan", formula=["1"], fill=red_fill),
            )
    detail_success_letter = get_column_letter(detail_headers.index("acierto") + 1)
    detail_ws.conditional_formatting.add(
        f"{detail_success_letter}2:{detail_success_letter}{len(detail) + 1}",
        FormulaRule(formula=[f'${detail_success_letter}2="Sí"'], fill=green_fill),
    )
    detail_ws.conditional_formatting.add(
        f"{detail_success_letter}2:{detail_success_letter}{len(detail) + 1}",
        FormulaRule(formula=[f'${detail_success_letter}2="No"'], fill=red_fill),
    )


    for row in summary_ws.iter_rows(min_row=6):
        for cell in row:
            header_row = 5 if cell.row <= end_overall else case_start
            header = summary_ws.cell(header_row, cell.column).value
            if header == "porcentaje_acierto":
                cell.number_format = "0.00%"
            elif header and ("segundos" in header):
                cell.number_format = "0.000000"
            elif header == "aceleracion_vs_matrix_rank":
                cell.number_format = "0.00x"
    for row in detail_ws.iter_rows(min_row=2):
        for cell in row:
            header = detail_ws.cell(1, cell.column).value
            if header == "tiempo_segundos":
                cell.number_format = "0.000000000"

    chart = BarChart()
    chart.type = "bar"
    chart.style = 10
    chart.title = "Tiempo mediano global por método"
    chart.y_axis.title = "Método"
    chart.x_axis.title = "Segundos"
    chart.add_data(Reference(summary_ws, min_col=11, min_row=5, max_row=end_overall),
                   titles_from_data=True)
    chart.set_categories(Reference(summary_ws, min_col=1, min_row=6, max_row=end_overall))
    chart.height = 7
    chart.width = 13
    summary_ws.add_chart(chart, "R5")

    style_sheet(summary_ws, "A6")
    style_sheet(detail_ws, "A2")
    style_sheet(config_ws, "A2")
    style_sheet(matrix_ws, "A2")
    style_sheet(methods_ws, "A2")
    summary_ws.column_dimensions["A"].width = 35
    config_ws.column_dimensions["A"].width = 32
    config_ws.column_dimensions["B"].width = 38
    config_ws.column_dimensions["C"].width = 88
    matrix_ws.column_dimensions["A"].width = 24
    matrix_ws.column_dimensions["B"].width = 34
    matrix_ws.column_dimensions["C"].width = 40
    matrix_ws.column_dimensions["D"].width = 78
    methods_ws.column_dimensions["A"].width = 36
    methods_ws.column_dimensions["B"].width = 22
    methods_ws.column_dimensions["C"].width = 29
    methods_ws.column_dimensions["D"].width = 21
    methods_ws.column_dimensions["E"].width = 72
    for ws in (config_ws, matrix_ws, methods_ws):
        for row in ws.iter_rows():
            for cell in row:
                cell.alignment = Alignment(vertical="center", wrap_text=True)
        for row_number in range(2, ws.max_row + 1):
            ws.row_dimensions[row_number].height = 30
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def main():
    """Parse the requested operation and dispatch it outside the timed region."""
    parser = argparse.ArgumentParser(
        description="10 matrices por familia y comparación con NumPy matrix_rank"
    )
    parser.add_argument("--matrices", type=int, default=10,
                        help="Cantidad de matrices por cada combinación familia-forma")
    parser.add_argument("--shapes", default="64x64,64x192,192x64")
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--rank-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).with_name("resultados_metodos_v2.xlsx"),
    )
    args = parser.parse_args()
    if args.matrices < 1:
        parser.error("--matrices debe ser al menos 1")
    if not 0 < args.rank_fraction <= 1:
        parser.error("--rank-fraction debe estar en (0, 1]")

    detail, methods, families, shapes = run_experiment(args)
    write_workbook(args.output, detail, methods, families, shapes, args)
    print(f"\nExcel generado: {args.output.resolve()}")
    print(f"Filas detalladas: {len(detail)}")


if __name__ == "__main__":
    main()
