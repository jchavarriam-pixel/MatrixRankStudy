"""Provide an interactive comparison and a separate entry point to the long campaign form. GUI defaults differ from the article plan."""

from __future__ import annotations

import argparse
import hashlib
import platform
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


import numpy as np
import scipy
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.formatting.rule import CellIsRule, FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

from experimento_10_matrices import (
    DETERMINISTIC_FAMILIES,
    expected_rank,
    make_trial_matrix,
    method_registry,
)
from matrices_literatura import FAMILIES, RANK_PARAMETER_FAMILIES, SOURCES


from rank_variants import VARIANT_INFO, REVISION

DEFAULT_OUTPUT = Path(__file__).with_name("resultados_articulo_v2.xlsx")

METHOD_INFO = {
    "RankLU acelerada GETRF": ("Base", "DGETRF", "BLAS 3", "Umbral fijo 1e-7."),
    "RankLU preordenado": ("Anterior", "Normas + DGETRF", "BLAS 2/3", "Columnas ordenadas por norma."),
    "RankLU adaptativo": ("Anterior", "DGETRF + rook", "Mixto", "Rook si GETRF detecta deficiencia."),
    "RankLU multistart": ("Anterior", "Tres DGETRF", "BLAS 3", "Tres órdenes de columnas."),
    "RankLU aleatorizado": ("Anterior", "DGEMM + DGETRF", "BLAS 3", "Mezcla aleatoria reproducible."),
    "RankLU rook BLAS": ("Anterior", "DGER + rook", "BLAS 2", "Pivoteo rook rectangular."),
    "RankLU completo BLAS": ("Anterior", "DGER + pivoteo completo", "BLAS 2", "Máximo de la submatriz."),
    "RankQR GEQP3": ("LAPACK", "DGEQP3", "BLAS 3", "QR con pivoteo de columnas."),
    "RankQR GEQP3RK BLAS3": ("Nueva", "DGEQP3RK", "BLAS 3", "QR truncado con parada temprana."),
    "Rango DGELSY": ("Nueva", "DGELSY", "BLAS 3", "Rango LAPACK de factorización ortogonal."),
    "RankSketch adaptativo BLAS3": ("Nueva", "DGEMM + DGEQRF/DORGQR", "BLAS 3", "Bosquejo de rango por bloques."),
    "RankGram SYRK DPSTRF": ("Nueva", "DSYRK + DPSTRF", "BLAS 3", "Gram menor; condición al cuadrado."),
    "RankUTV bloques BLAS3": ("Nueva", "DGEMM + DGEQRF/DORGQR", "BLAS 3", "Variante por bloques inspirada en randUTV."),
    "NumPy matrix_rank": ("Referencia", "numpy.linalg.matrix_rank", "SVD", "Referencia estándar de NumPy."),
}


METHOD_INFO.update(VARIANT_INFO)

@dataclass
class Settings:
    matrices: int
    seed: int
    rank_fraction: float
    warmup: int
    shapes: list[tuple[int, int]]
    size_mode: str
    families: list[str]
    method_names: list[str]
    shuffle_methods: bool
    output: Path


def parse_shape(text):
    """Parse one rectangular shape into positive row and column counts."""
    rows, columns = map(int, text.lower().strip().split("x"))
    if rows < 1 or columns < 1:
        raise ValueError("Las dimensiones deben ser positivas")
    return rows, columns


def fixed_shapes(text):
    """Build the requested set of fixed dimensions."""
    return list(dict.fromkeys(parse_shape(item) for item in text.split(",") if item.strip()))


def progressive_shapes(start, end, levels):
    """Generate the dimension sequence for a progressive comparison."""
    if levels < 2:
        return [parse_shape(start)]
    a, b = parse_shape(start), parse_shape(end)
    values = [
        (round(a[0] + i * (b[0] - a[0]) / (levels - 1)),
         round(a[1] + i * (b[1] - a[1]) / (levels - 1)))
        for i in range(levels)
    ]
    return list(dict.fromkeys(values))


def _selected_methods(names):
    """Select estimators by registry name before timing."""
    methods = method_registry()
    if not names:
        return methods
    wanted = set(names)
    selected = [item for item in methods if item[0] in wanted]
    missing = wanted - {item[0] for item in selected}
    if missing:
        raise ValueError("Métodos desconocidos: " + ", ".join(sorted(missing)))
    return selected


def run_experiment(settings, progress=lambda done, total, text: None):
    """Generate matched inputs and accumulate ranks and times for the selected methods."""
    methods = _selected_methods(settings.method_names)
    total = len(settings.families) * len(settings.shapes) * settings.matrices
    detail, done = [], 0
    seed_sequence = np.random.SeedSequence(settings.seed)
    matrix_seeds = iter(seed_sequence.generate_state(total, dtype=np.uint32))
    order_rng = np.random.default_rng(settings.seed ^ 0xA5A5A5A5)

    for size_index, (rows, columns) in enumerate(settings.shapes, 1):

        warm_seed = int(np.random.SeedSequence(
            [settings.seed, size_index, 0xC0DE]
        ).generate_state(1, dtype=np.uint32)[0])
        warm_rank = max(1, round(settings.rank_fraction * min(rows, columns)))
        warm = make_trial_matrix("gaussian", rows, columns, warm_rank, warm_seed)
        for _, _, function in methods:
            for _ in range(settings.warmup):
                function(np.array(warm, order="F", copy=True))

        for family in settings.families:
            target = expected_rank(family, rows, columns, settings.rank_fraction)
            for matrix_number in range(1, settings.matrices + 1):
                matrix_seed = int(next(matrix_seeds))
                A = make_trial_matrix(family, rows, columns, target, matrix_seed)
                execution = list(methods)
                if settings.shuffle_methods:
                    order_rng.shuffle(execution)

                for method_order, (method_name, result_kind, function) in enumerate(execution, 1):
                    error, computed, elapsed_ns = "", None, None
                    try:
                        input_matrix = np.array(A, dtype=np.float64, order="F", copy=True)
                        # Only the estimator call belongs inside this interval.
                        start = time.perf_counter_ns()
                        computed = int(function(input_matrix))
                        elapsed_ns = time.perf_counter_ns() - start
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"

                    detail.append({
                        "familia": family,
                        "fuente": SOURCES[family],
                        "indice_tamano": size_index,
                        "filas": rows,
                        "columnas": columns,
                        "forma": f"{rows}x{columns}",
                        "matriz_numero": matrix_number,
                        "semilla_matriz": matrix_seed,
                        "orden_ejecucion": method_order,
                        "rango_esperado": target,
                        "metodo": method_name,
                        "tipo_resultado": result_kind,
                        "tiempo_nanosegundos": elapsed_ns,
                        "tiempo_segundos": elapsed_ns / 1e9 if elapsed_ns is not None else None,
                        "rango_calculado": computed,
                        "error_absoluto_rango": abs(computed - target) if computed is not None else None,
                        "acierto_numerico": int(computed == target) if computed is not None else 0,
                        "acierto": "Sí" if computed == target else "No",
                        "error_ejecucion": error,
                    })
                done += 1
                progress(done, total, f"{family} {rows}x{columns}: matriz {matrix_number}/{settings.matrices}")
    return detail, methods


def _mode(values):
    """Return the most frequent value and its count, suppressing modes of frequency one."""
    if not values:
        return None, 0
    counts = Counter(values)
    value, frequency = counts.most_common(1)[0]
    return (value if frequency > 1 else None), frequency


def aggregate(detail, keys):
    """Group trial records and summarize time and rank recovery."""
    groups = defaultdict(list)
    for row in detail:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, rows in groups.items():
        times_ns = [row["tiempo_nanosegundos"] for row in rows if row["tiempo_nanosegundos"] is not None]
        times = np.asarray(times_ns, dtype=np.float64) / 1e9
        hits = [row["acierto_numerico"] for row in rows]
        mode_ns, mode_frequency = _mode(times_ns)
        successes = sum(hits)
        failures = len(hits) - successes
        hit_mode = "Sí" if successes > failures else "No" if failures > successes else "Empate"
        item = dict(zip(keys, key))
        item.update({
            "pruebas_programadas": len(rows),
            "pruebas_completadas": len(times_ns),
            "errores_ejecucion": sum(bool(row["error_ejecucion"]) for row in rows),
            "aciertos": successes,
            "fallos": failures,
            "porcentaje_acierto": successes / len(hits),
            "media_acierto": statistics.mean(hits),
            "mediana_acierto": statistics.median(hits),
            "moda_acierto": hit_mode,
            "desviacion_acierto": statistics.pstdev(hits),
            "varianza_acierto": statistics.pvariance(hits),
            "tiempo_total_segundos": float(times.sum()) if times.size else None,
            "tiempo_media_segundos": float(times.mean()) if times.size else None,
            "tiempo_mediana_segundos": float(np.median(times)) if times.size else None,
            "tiempo_moda_segundos": mode_ns / 1e9 if mode_ns is not None else None,
            "frecuencia_moda_tiempo": mode_frequency,
            "tiempo_desviacion_segundos": float(times.std()) if times.size else None,
            "tiempo_varianza_segundos2": float(times.var()) if times.size else None,
            "tiempo_cv": float(times.std() / times.mean()) if times.size and times.mean() else None,
            "tiempo_minimo_segundos": float(times.min()) if times.size else None,
            "tiempo_q1_segundos": float(np.percentile(times, 25)) if times.size else None,
            "tiempo_q3_segundos": float(np.percentile(times, 75)) if times.size else None,
            "tiempo_maximo_segundos": float(times.max()) if times.size else None,
            "ic95_media_margen_segundos": (1.96 * float(times.std()) / np.sqrt(times.size)
                                             if times.size else None),
            "error_medio_rango": statistics.mean(
                row["error_absoluto_rango"] for row in rows
                if row["error_absoluto_rango"] is not None
            ) if any(row["error_absoluto_rango"] is not None for row in rows) else None,
        })
        output.append(item)
    return output


def add_speedup(records, context_keys):
    """Compare elapsed times against the matched NumPy reference."""
    baseline = {}
    for row in records:
        if row["metodo"] == "NumPy matrix_rank":
            baseline[tuple(row[key] for key in context_keys)] = row["tiempo_mediana_segundos"]
    for row in records:
        reference = baseline.get(tuple(row[key] for key in context_keys))
        value = row["tiempo_mediana_segundos"]
        row["aceleracion_vs_matrix_rank"] = reference / value if reference and value else None


SUMMARY_FIELDS = [
    "pruebas_programadas", "pruebas_completadas", "errores_ejecucion",
    "aciertos", "fallos", "porcentaje_acierto", "media_acierto",
    "mediana_acierto", "moda_acierto", "desviacion_acierto", "varianza_acierto",
    "tiempo_total_segundos", "tiempo_media_segundos", "tiempo_mediana_segundos",
    "tiempo_moda_segundos", "frecuencia_moda_tiempo",
    "tiempo_desviacion_segundos", "tiempo_varianza_segundos2", "tiempo_cv",
    "tiempo_minimo_segundos", "tiempo_q1_segundos", "tiempo_q3_segundos",
    "tiempo_maximo_segundos", "ic95_media_margen_segundos",
    "error_medio_rango", "aceleracion_vs_matrix_rank",
]


def _table(ws, row, headers, records, name):
    """Write the tabular data used by the summary workbook."""
    for column, header in enumerate(headers, 1):
        ws.cell(row, column, header)
    for record in records:
        row += 1
        for column, header in enumerate(headers, 1):
            ws.cell(row, column, record.get(header))
    table = Table(displayName=name, ref=f"A{row-len(records)}:{get_column_letter(len(headers))}{row}")
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    ws.add_table(table)
    return row


def _style(ws, freeze="A2"):
    """Apply a consistent header and worksheet layout."""
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = freeze
    ws.auto_filter.ref = None
    for row in ws.iter_rows():
        for cell in row:
            cell.font = Font(name="Arial", size=10, bold=cell.font.bold, color=cell.font.color)
            cell.alignment = Alignment(vertical="center")
    for column in range(1, ws.max_column + 1):
        values = [len(str(ws.cell(row, column).value)) for row in range(1, min(ws.max_row, 300) + 1)
                  if ws.cell(row, column).value is not None]
        ws.column_dimensions[get_column_letter(column)].width = min(42, max(values + [9]) + 2)


def _formats(ws, header_row=1):
    """Set number formats for the relevant report columns."""
    headers = {cell.column: cell.value for cell in ws[header_row]}
    for row in ws.iter_rows(min_row=header_row + 1):
        for cell in row:
            header = headers.get(cell.column, "") or ""
            if "porcentaje" in header or header in {
                "media_acierto", "desviacion_acierto", "varianza_acierto"
            }:
                cell.number_format = "0.00%"
            elif "segundos" in header:
                cell.number_format = "0.000000000"
            elif header in {"tiempo_cv", "aceleracion_vs_matrix_rank"}:
                cell.number_format = "0.00x"


def _chart(ws, source_ws, data_col, title, anchor, percent=False):
    """Build a chart using references into the workbook."""
    chart = BarChart()
    chart.type = "bar"
    chart.style = 10
    chart.title = title
    chart.height, chart.width = 7.5, 14
    chart.add_data(Reference(source_ws, min_col=data_col, min_row=4,
                             max_row=4 + source_ws["A1"].value), titles_from_data=True)
    chart.set_categories(Reference(source_ws, min_col=1, min_row=5,
                                   max_row=4 + source_ws["A1"].value))
    if percent:
        chart.x_axis.numFmt = "0%"
    ws.add_chart(chart, anchor)


def write_workbook(settings, detail, methods):
    """Assemble the detailed report and save it to the requested path."""
    global_rows = aggregate(detail, ["metodo"])
    family_rows = aggregate(detail, ["metodo", "familia"])
    size_rows = aggregate(detail, ["metodo", "indice_tamano", "filas", "columnas", "forma"])
    case_rows = aggregate(detail, ["metodo", "familia", "indice_tamano", "filas", "columnas", "forma"])
    add_speedup(global_rows, [])
    add_speedup(family_rows, ["familia"])
    add_speedup(size_rows, ["indice_tamano", "filas", "columnas"])
    add_speedup(case_rows, ["familia", "indice_tamano", "filas", "columnas"])

    book = Workbook()
    dash = book.active
    dash.title = "Panel"
    sheets = {
        "global": book.create_sheet("Resumen global"),
        "family": book.create_sheet("Por familia"),
        "size": book.create_sheet("Por tamaño"),
        "case": book.create_sheet("Tipo y dimensión"),
        "scale": book.create_sheet("Escalabilidad"),
        "profiles": book.create_sheet("Perfiles por familia"),
        "raw": book.create_sheet("Datos crudos"),
        "config": book.create_sheet("Configuración"),
        "methods": book.create_sheet("Métodos"),
        "matrices": book.create_sheet("Matrices"),
        "environment": book.create_sheet("Entorno"),
    }

    dash["A1"] = len(global_rows)
    dash["A2"] = "Comparación reproducible de métodos de rango"
    dash["A2"].font = Font(name="Arial", size=16, bold=True, color="1F4E78")
    dash["A3"] = ("Los tiempos excluyen generación, copia externa y calentamiento; incluyen las copias internas de cada método. "
                  "Menor tiempo y desviación son mejores; mayor acierto y aceleración son mejores.")
    dash.merge_cells("A3:P3")
    dash_headers = ["metodo", "tiempo_media_segundos", "tiempo_mediana_segundos",
                    "tiempo_desviacion_segundos", "tiempo_cv", "porcentaje_acierto",
                    "aciertos", "fallos", "aceleracion_vs_matrix_rank"]
    for col, header in enumerate(dash_headers, 1):
        dash.cell(4, col, header)
    for row_number, record in enumerate(global_rows, 5):
        for col, header in enumerate(dash_headers, 1):
            dash.cell(row_number, col, record.get(header))
    panel_table = Table(displayName="PanelGlobal", ref=f"A4:I{4 + len(global_rows)}")
    panel_table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    dash.add_table(panel_table)

    global_headers = ["metodo"] + SUMMARY_FIELDS
    family_headers = ["metodo", "familia"] + SUMMARY_FIELDS
    size_headers = ["metodo", "indice_tamano", "filas", "columnas", "forma"] + SUMMARY_FIELDS
    case_headers = ["metodo", "familia", "indice_tamano", "filas", "columnas", "forma"] + SUMMARY_FIELDS
    _table(sheets["global"], 1, global_headers, global_rows, "ResumenGlobal")
    _table(sheets["family"], 1, family_headers, family_rows, "ResumenFamilia")
    _table(sheets["size"], 1, size_headers, size_rows, "ResumenTamano")
    _table(sheets["case"], 1, case_headers, case_rows, "ResumenConfiguracion")
    _table(sheets["raw"], 1, list(detail[0]), detail, "DatosCrudos")


    scale = sheets["scale"]
    method_names = [item[0] for item in methods]
    scale.append(["indice_tamano", "forma"] + method_names)
    size_lookup = {(row["indice_tamano"], row["metodo"]): row["tiempo_mediana_segundos"]
                   for row in size_rows}
    for index, shape in enumerate(settings.shapes, 1):
        scale.append([index, f"{shape[0]}x{shape[1]}"] +
                     [size_lookup.get((index, name)) for name in method_names])
    for row in scale.iter_rows(min_row=2, min_col=3):
        for cell in row:
            cell.number_format = "0.000000000"
    scale_table = Table(displayName="EscalabilidadMetodos",
                        ref=f"A1:{get_column_letter(2+len(method_names))}{scale.max_row}")
    scale_table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    scale.add_table(scale_table)
    line = LineChart()
    line.title = "Tiempo mediano por tamaño"
    line.y_axis.title, line.x_axis.title = "Segundos", "Tamaño"
    line.height, line.width = 12, 24
    line.add_data(Reference(scale, min_col=3, max_col=2 + len(method_names),
                            min_row=1, max_row=scale.max_row), titles_from_data=True)
    line.set_categories(Reference(scale, min_col=2, min_row=2, max_row=scale.max_row))
    scale.add_chart(line, "A5")

    profiles = sheets["profiles"]
    time_lookup = {(row["familia"], row["metodo"]): row["tiempo_mediana_segundos"]
                   for row in family_rows}
    hit_lookup = {(row["familia"], row["metodo"]): row["porcentaje_acierto"]
                  for row in family_rows}
    profiles.append(["familia"] + method_names)
    for family in settings.families:
        profiles.append([family] + [time_lookup.get((family, name)) for name in method_names])
    hit_start = profiles.max_row + 3
    profiles.cell(hit_start, 1, "familia")
    for column, name in enumerate(method_names, 2):
        profiles.cell(hit_start, column, name)
    for offset, family in enumerate(settings.families, 1):
        profiles.cell(hit_start + offset, 1, family)
        for column, name in enumerate(method_names, 2):
            profiles.cell(hit_start + offset, column, hit_lookup.get((family, name)))
    for row in profiles.iter_rows(min_row=2, max_row=1 + len(settings.families), min_col=2):
        for cell in row:
            cell.number_format = "0.000000000"
    for row in profiles.iter_rows(min_row=hit_start + 1,
                                  max_row=hit_start + len(settings.families), min_col=2):
        for cell in row:
            cell.number_format = "0.00%"
    family_time = LineChart()
    family_time.title = "Tiempo mediano por familia"
    family_time.y_axis.title, family_time.x_axis.title = "Segundos", "Familia"
    family_time.height, family_time.width = 12, 24
    family_time.add_data(Reference(profiles, min_col=2, max_col=1 + len(method_names),
                                   min_row=1, max_row=1 + len(settings.families)),
                         titles_from_data=True)
    family_time.set_categories(Reference(profiles, min_col=1, min_row=2,
                                         max_row=1 + len(settings.families)))
    profiles.add_chart(family_time, "A28")
    family_hits = LineChart()
    family_hits.title = "Porcentaje de acierto por familia"
    family_hits.y_axis.title, family_hits.x_axis.title = "Acierto", "Familia"
    family_hits.y_axis.numFmt = "0%"
    family_hits.height, family_hits.width = 12, 24
    family_hits.add_data(Reference(profiles, min_col=2, max_col=1 + len(method_names),
                                   min_row=hit_start, max_row=hit_start + len(settings.families)),
                         titles_from_data=True)
    family_hits.set_categories(Reference(profiles, min_col=1, min_row=hit_start + 1,
                                         max_row=hit_start + len(settings.families)))
    profiles.add_chart(family_hits, "A52")

    config = sheets["config"]
    config_rows = [
        ("Parámetro", "Valor", "Interpretación"),
        ("Matrices por familia y tamaño", settings.matrices, "Cantidad de muestras independientes."),
        ("Semilla maestra", settings.seed, "Reproduce semillas, matrices y orden de métodos."),
        ("Modo de tamaños", settings.size_mode, "Fijo o progresivo."),
        ("Tamaños", ", ".join(f"{m}x{n}" for m, n in settings.shapes), "Dimensiones efectivamente usadas."),
        ("Familias", ", ".join(settings.families), "Generadores seleccionados."),
        ("Métodos", len(methods), "Cantidad de algoritmos comparados."),
        ("Fracción de rango", settings.rank_fraction, "Aplica a familias de rango prescrito."),
        ("Calentamientos por método y tamaño", settings.warmup, "Fuera del cronómetro."),
        ("Orden aleatorio de métodos", "Sí" if settings.shuffle_methods else "No", "Reduce sesgo de posición; usa la semilla maestra."),
        ("Unidad primaria", "nanosegundos", "Medida de perf_counter_ns; también se informa en segundos."),
        ("Moda del tiempo", "Solo si un valor se repite", "Si todos los tiempos son distintos queda vacía; se informa su frecuencia."),
        ("Referencia correcta", "Rango fijado por construcción", "No depende de otro algoritmo."),
    ]
    for row in config_rows:
        config.append(row)
    t = Table(displayName="Configuracion", ref=f"A1:C{len(config_rows)}")
    t.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    config.add_table(t)

    method_ws = sheets["methods"]
    method_ws.append(("Método", "Grupo", "Núcleo", "BLAS dominante", "Descripción"))
    for name, _, _ in methods:
        method_ws.append((name,) + METHOD_INFO.get(
            name, ("Otro artículo", "LUP externo", "Mixto", "Implementación conservada del otro artículo.")))
    t = Table(displayName="Metodos", ref=f"A1:E{method_ws.max_row}")
    t.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    method_ws.add_table(t)

    matrix_ws = sheets["matrices"]
    matrix_ws.append(("Familia", "Fuente", "Filas", "Columnas", "Forma",
                      "Rango esperado", "Matrices generadas", "Variación"))
    for family in settings.families:
        for rows, columns in settings.shapes:
            matrix_ws.append((
                family, SOURCES[family], rows, columns, f"{rows}x{columns}",
                expected_rank(family, rows, columns, settings.rank_fraction),
                settings.matrices,
                "aleatoria reproducible" if family not in DETERMINISTIC_FAMILIES
                else "permutaciones reproducibles",
            ))
    t = Table(displayName="Matrices", ref=f"A1:H{matrix_ws.max_row}")
    t.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    matrix_ws.add_table(t)

    environment = sheets["environment"]
    environment_rows = [
        ("Elemento", "Valor"),
        ("Fecha y hora de finalización", time.strftime("%Y-%m-%d %H:%M:%S")),
        ("Sistema", platform.platform()),
        ("Procesador", platform.processor()),
        ("Python", sys.version.replace("\n", " ")),
        ("NumPy", np.__version__),
        ("SciPy", scipy.__version__),
        ("Revisión de algoritmos", REVISION),
        ("SHA256 fuentes Python", hashlib.sha256(b"".join(
            path.name.encode("utf-8") + path.read_bytes()
            for path in sorted(Path(__file__).parent.glob("*.py"))
        )).hexdigest()),
        ("Biblioteca NumPy", str(getattr(np.__config__, "CONFIG", {}))),
        ("Biblioteca SciPy", str(getattr(scipy.__config__, "CONFIG", {}))),
        ("Resolución perf_counter", time.get_clock_info("perf_counter").resolution),
    ]
    for row in environment_rows:
        environment.append(row)
    t = Table(displayName="Entorno", ref=f"A1:B{environment.max_row}")
    t.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    environment.add_table(t)


    _chart(dash, dash, 3, "Tiempo mediano por método", "K4")
    _chart(dash, dash, 2, "Tiempo medio por método", "K20")
    _chart(dash, dash, 4, "Desviación del tiempo", "K36")
    _chart(dash, dash, 6, "Porcentaje de acierto", "K52", percent=True)
    _chart(dash, dash, 9, "Aceleración frente a matrix_rank", "K68")
    hit_chart = BarChart()
    hit_chart.type, hit_chart.grouping, hit_chart.overlap = "bar", "stacked", 100
    hit_chart.style, hit_chart.title = 10, "Aciertos y fallos"
    hit_chart.height, hit_chart.width = 7.5, 14
    hit_chart.add_data(Reference(dash, min_col=7, max_col=8, min_row=4,
                                 max_row=4 + len(global_rows)), titles_from_data=True)
    hit_chart.set_categories(Reference(dash, min_col=1, min_row=5,
                                       max_row=4 + len(global_rows)))
    dash.add_chart(hit_chart, "K84")

    green, red = PatternFill("solid", fgColor="E2F0D9"), PatternFill("solid", fgColor="FCE4D6")
    raw = sheets["raw"]
    hit_col = list(detail[0]).index("acierto") + 1
    letter = get_column_letter(hit_col)
    raw.conditional_formatting.add(f"{letter}2:{letter}{raw.max_row}",
                                   FormulaRule(formula=[f'${letter}2="Sí"'], fill=green))
    raw.conditional_formatting.add(f"{letter}2:{letter}{raw.max_row}",
                                   FormulaRule(formula=[f'${letter}2="No"'], fill=red))
    for ws in (sheets["global"], sheets["family"], sheets["size"], sheets["case"]):
        percentage_col = next(cell.column for cell in ws[1] if cell.value == "porcentaje_acierto")
        col_letter = get_column_letter(percentage_col)
        ws.conditional_formatting.add(f"{col_letter}2:{col_letter}{ws.max_row}",
                                      CellIsRule(operator="equal", formula=["1"], fill=green))
        ws.conditional_formatting.add(f"{col_letter}2:{col_letter}{ws.max_row}",
                                      CellIsRule(operator="lessThan", formula=["1"], fill=red))

    for ws in book.worksheets:
        _style(ws, "A5" if ws is dash else "A2")
        _formats(ws, 4 if ws is dash else 1)
    dash["A1"].font = Font(color="FFFFFF")
    dash.row_dimensions[1].hidden = True
    dash.column_dimensions["A"].width = 34
    config.column_dimensions["C"].width = 72
    method_ws.column_dimensions["E"].width = 66
    for ws in (config, method_ws, matrix_ws, environment):
        for row in ws.iter_rows():
            for cell in row:
                cell.alignment = Alignment(vertical="center", wrap_text=True)

    settings.output.parent.mkdir(parents=True, exist_ok=True)
    book.save(settings.output)


def execute(settings, progress=lambda done, total, text: None):
    """Run the selected comparison and export its report."""
    detail, methods = run_experiment(settings, progress)
    write_workbook(settings, detail, methods)
    return len(detail)


def build_parser():
    """Declare command-line options shared by the interface and batch runner."""
    parser = argparse.ArgumentParser(description="Comparador reproducible de métodos de rango")
    parser.add_argument("--gui", action="store_true", help="Abrir interfaz gráfica")
    parser.add_argument("--matrices", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--rank-fraction", type=float, default=0.5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--size-mode", choices=("fixed", "progressive"), default="fixed")
    parser.add_argument("--shapes", default="64x64,64x192,192x64")
    parser.add_argument("--start-shape", default="32x32")
    parser.add_argument("--end-shape", default="512x512")
    parser.add_argument("--levels", type=int, default=6)
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--methods", default="", help="Nombres exactos separados por |; vacío usa todos")
    parser.add_argument("--fixed-order", action="store_true", help="No aleatorizar el orden de métodos")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def settings_from_args(args):
    """Convert parsed options into the experiment configuration."""
    shapes = (fixed_shapes(args.shapes) if args.size_mode == "fixed" else
              progressive_shapes(args.start_shape, args.end_shape, args.levels))
    families = [item.strip() for item in args.families.split(",") if item.strip()]
    unknown = set(families) - set(FAMILIES)
    if unknown:
        raise ValueError("Familias desconocidas: " + ", ".join(sorted(unknown)))
    if args.matrices < 1 or args.warmup < 0 or not 0 < args.rank_fraction <= 1:
        raise ValueError("Matrices ≥ 1, calentamientos ≥ 0 y fracción de rango en (0,1]")
    return Settings(args.matrices, args.seed, args.rank_fraction, args.warmup,
                    shapes, args.size_mode, families,
                    [item for item in args.methods.split("|") if item],
                    not args.fixed_order, args.output)


def build_method_selector(parent, available):
    """Display related variants together while preserving distinct registry entries."""
    import tkinter as tk
    from tkinter import ttk

    variables = {name: tk.BooleanVar(master=parent, value=True) for name in available}
    groups = [
        ("Controles", [("Referencias conservadas", [name for name in available
            if name in ("NumPy matrix_rank", "RankLU acelerada GETRF") or "otro_articulo" in name])]),
        ("LU", [
            ("Columnas preordenadas", ["RankLU preordenado"]),
            ("Adaptativo · cambia el respaldo", ["RankLU adaptativo", "RankLU adaptativo completo"]),
            ("Multistart · varios órdenes de columnas", ["RankLU multistart", "RankLU multistart con respaldo QR"]),
            ("Aleatorizado · mezcla de columnas", ["RankLU aleatorizado", "RankLU aleatorizado con respaldo QR"]),
            ("Pivoteo escalar · BLAS 2", ["RankLU rook BLAS", "RankLU completo BLAS"]),
            ("Paneles · actualizaciones BLAS 3", ["RankLU paneles normas BLAS3", "RankLU paneles QR BLAS3"]),
        ]),
        ("QR / GELSY", [("Factorizaciones ortogonales", ["RankQR GEQP3", "RankQR GEQP3RK BLAS3", "Rango DGELSY"])]),
        ("Gram", [("Gram–Cholesky · con o sin respaldo", ["RankGram SYRK DPSTRF", "RankGram con respaldo QR"])]),
        ("Sketch", [("Misma base de muestreo · tres perfiles", ["RankSketch adaptativo BLAS3", "RankSketch equilibrado BLAS3", "RankSketch reortogonalizado BLAS3"])]),
        ("UTV", [("Misma base de muestreo bilateral · tres perfiles", ["RankUTV bloques BLAS3", "RankUTV equilibrado BLAS3", "RankUTV reortogonalizado BLAS3"])]),
    ]
    covered = {name for _, sections in groups for _, names in sections for name in names}
    remaining = [name for name in available if name not in covered]
    if remaining:
        groups.append(("Otros", [("Métodos adicionales", remaining)]))

    def select(names, value):
        """Update the chosen method group."""
        for name in names:
            variables[name].set(value)

    toolbar = ttk.Frame(parent)
    toolbar.pack(fill="x", pady=(0, 6))
    count = tk.StringVar(master=parent)

    def refresh(*_):
        """Redraw the current method selection."""
        count.set(f"{sum(v.get() for v in variables.values())} de {len(variables)} métodos seleccionados")

    for variable in variables.values():
        variable.trace_add("write", refresh)
    refresh()
    ttk.Label(toolbar, textvariable=count).pack(side="left")
    ttk.Button(toolbar, text="Seleccionar todos", command=lambda: select(available, True)).pack(side="right", padx=4)
    ttk.Button(toolbar, text="Quitar todos", command=lambda: select(available, False)).pack(side="right")
    ttk.Label(parent, text="Las pestañas agrupan métodos relacionados. Dentro de LU, cada recuadro reúne una familia. "
              "Los perfiles describen su diseño; la comparación determinará sus tiempos y aciertos.",
              wraplength=820).pack(anchor="w", pady=(0, 8))
    notebook = ttk.Notebook(parent)
    notebook.pack(fill="both", expand=True)
    for title, sections in groups:
        names = [name for _, entries in sections for name in entries if name in variables]
        if not names:
            continue
        page = ttk.Frame(notebook, padding=8)
        notebook.add(page, text=f"{title} ({len(names)})")
        actions = ttk.Frame(page)
        actions.pack(fill="x", pady=(0, 5))
        ttk.Button(actions, text="Seleccionar esta familia",
                   command=lambda names=names: select(names, True)).pack(side="left", padx=(0, 5))
        ttk.Button(actions, text="Quitar esta familia",
                   command=lambda names=names: select(names, False)).pack(side="left")
        body = ttk.Frame(page)
        body.pack(fill="both", expand=True)
        columns = 2 if title == "LU" else 1
        for index, (heading, entries) in enumerate(sections):
            section = ttk.LabelFrame(body, text=heading, padding=8)
            section.grid(row=index // columns, column=index % columns, sticky="nsew", padx=3, pady=4)
            body.columnconfigure(index % columns, weight=1, uniform="families")
            for name in entries:
                if name not in variables:
                    continue
                ttk.Checkbutton(section, text=name, variable=variables[name]).pack(anchor="w")
                description = METHOD_INFO.get(name, ("", "", "", "Programa externo conservado sin modificaciones."))[3]
                ttk.Label(section, text=description, wraplength=365 if columns == 2 else 780,
                          foreground="#555555").pack(anchor="w", padx=(22, 0), pady=(0, 6))
    return variables


def launch_gui():
    """Create the interactive comparison window and dispatch background work."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Comparador de métodos de rango")
    root.geometry("980x780")
    root.minsize(900, 700)
    variables = {
        "matrices": tk.StringVar(value="10"), "seed": tk.StringVar(value="20260911"),
        "rank": tk.StringVar(value="0.5"), "warmup": tk.StringVar(value="1"),
        "mode": tk.StringVar(value="fixed"), "shapes": tk.StringVar(value="64x64,64x192,192x64"),
        "start": tk.StringVar(value="32x32"), "end": tk.StringVar(value="512x512"),
        "levels": tk.StringVar(value="6"), "shuffle": tk.BooleanVar(value=True),
        "output": tk.StringVar(value=str(DEFAULT_OUTPUT)),
    }
    canvas = tk.Canvas(root, highlightthickness=0)
    scrollbar = ttk.Scrollbar(root, orient="vertical", command=canvas.yview)
    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    canvas.configure(yscrollcommand=scrollbar.set)
    outer = ttk.Frame(canvas, padding=12)
    frame_id = canvas.create_window((0, 0), window=outer, anchor="nw")
    outer.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>", lambda event: canvas.itemconfigure(frame_id, width=event.width))
    ttk.Label(outer, text="Comparación reproducible para artículo",
              font=("Segoe UI", 16, "bold")).pack(anchor="w", pady=(0, 10))

    basic = ttk.LabelFrame(outer, text="Experimento", padding=10)
    basic.pack(fill="x")
    fields = (("Matrices por familia y tamaño", "matrices"), ("Semilla", "seed"),
              ("Fracción de rango", "rank"), ("Calentamientos", "warmup"))
    for column, (label, key) in enumerate(fields):
        ttk.Label(basic, text=label).grid(row=0, column=column, sticky="w", padx=4)
        ttk.Entry(basic, textvariable=variables[key], width=20).grid(row=1, column=column, sticky="ew", padx=4)
        basic.columnconfigure(column, weight=1)
    ttk.Checkbutton(basic, text="Aleatorizar orden de métodos de forma reproducible",
                    variable=variables["shuffle"]).grid(row=2, column=0, columnspan=4, sticky="w", pady=(8, 0))

    sizes = ttk.LabelFrame(outer, text="Tamaños", padding=10)
    sizes.pack(fill="x", pady=8)
    ttk.Radiobutton(sizes, text="Lista fija", variable=variables["mode"], value="fixed").grid(row=0, column=0, sticky="w")
    ttk.Entry(sizes, textvariable=variables["shapes"], width=62).grid(row=0, column=1, columnspan=5, sticky="ew", padx=6)
    ttk.Radiobutton(sizes, text="Progresivos", variable=variables["mode"], value="progressive").grid(row=1, column=0, sticky="w", pady=5)
    for column, (label, key) in enumerate((("Inicio", "start"), ("Final", "end"), ("Niveles", "levels")), 1):
        ttk.Label(sizes, text=label).grid(row=1, column=2*column-1, sticky="e")
        ttk.Entry(sizes, textvariable=variables[key], width=12).grid(row=1, column=2*column, padx=4)
    sizes.columnconfigure(1, weight=1)

    families_box = ttk.LabelFrame(outer, text="Familias de matrices", padding=10)
    families_box.pack(fill="x")
    family_vars = {name: tk.BooleanVar(value=True) for name in FAMILIES}
    for index, name in enumerate(FAMILIES):
        ttk.Checkbutton(families_box, text=name, variable=family_vars[name]).grid(
            row=index // 5, column=index % 5, sticky="w", padx=8, pady=2)

    method_box = ttk.LabelFrame(outer, text="Métodos", padding=10)
    method_box.pack(fill="x", pady=8)
    available = [item[0] for item in method_registry()]
    method_vars = build_method_selector(method_box, available)

    output = ttk.Frame(outer)
    output.pack(fill="x")
    ttk.Label(output, text="Excel de salida").pack(side="left")
    ttk.Entry(output, textvariable=variables["output"]).pack(side="left", fill="x", expand=True, padx=6)
    ttk.Button(output, text="Examinar", command=lambda: variables["output"].set(
        filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")])
        or variables["output"].get())).pack(side="left")

    progress_var, status_var = tk.DoubleVar(), tk.StringVar(value="Listo")
    ttk.Progressbar(outer, variable=progress_var, maximum=100).pack(fill="x", pady=(12, 4))
    ttk.Label(outer, textvariable=status_var).pack(anchor="w")
    button_row = ttk.Frame(outer)
    button_row.pack(fill="x", pady=8)

    def start():
        """Start the selected work with its current settings."""
        try:
            mode = variables["mode"].get()
            shapes = (fixed_shapes(variables["shapes"].get()) if mode == "fixed" else
                      progressive_shapes(variables["start"].get(), variables["end"].get(),
                                         int(variables["levels"].get())))
            chosen_families = [name for name, value in family_vars.items() if value.get()]
            chosen_methods = [name for name, value in method_vars.items() if value.get()]
            settings = Settings(int(variables["matrices"].get()), int(variables["seed"].get()),
                                float(variables["rank"].get()), int(variables["warmup"].get()),
                                shapes, mode, chosen_families, chosen_methods,
                                variables["shuffle"].get(), Path(variables["output"].get()))
            if not chosen_families or not chosen_methods:
                raise ValueError("Seleccione al menos una familia y un método")
            if settings.matrices < 1 or settings.warmup < 0 or not 0 < settings.rank_fraction <= 1:
                raise ValueError("Matrices ≥ 1, calentamientos ≥ 0 y fracción de rango en (0,1]")
        except Exception as exc:
            messagebox.showerror("Configuración inválida", str(exc))
            return
        run_button.config(state="disabled")
        night_button.config(state="disabled")

        def report(done, total, text):
            """Forward status to the interface through the event queue."""
            root.after(0, lambda: (progress_var.set(100 * done / total), status_var.set(text)))

        def worker():
            """Execute the selected comparison without blocking the Tk event loop."""
            try:
                rows = execute(settings, report)
                root.after(0, lambda: (status_var.set(f"Terminado: {rows} mediciones"),
                                        messagebox.showinfo("Experimento terminado", f"Excel generado:\n{settings.output}")))
            except Exception as exc:
                root.after(0, lambda e=exc: messagebox.showerror("Error", str(e)))
            finally:
                root.after(0, lambda: (run_button.config(state="normal"), night_button.config(state="normal")))

        threading.Thread(target=worker, daemon=True).start()

    def open_campaign():
        """Open the long-running campaign form."""
        from campana_formulario import launch_campaign
        launch_campaign(root, [n for n,v in method_vars.items() if v.get()],
                        [n for n,v in family_vars.items() if v.get()])

    night_button = ttk.Button(button_row, text="Campaña nocturna / varias etapas…", command=open_campaign)
    night_button.pack(side="left")
    run_button = ttk.Button(button_row, text="Ejecutar y generar Excel", command=start)
    run_button.pack(side="right")
    ttk.Button(button_row, text="Cerrar", command=root.destroy).pack(side="right", padx=8)
    root.mainloop()


def main():
    """Parse the requested operation and dispatch it outside the timed region."""
    parser = build_parser()
    args = parser.parse_args()
    if args.gui or len(sys.argv) == 1:
        launch_gui()
        return
    settings = settings_from_args(args)
    rows = execute(settings, lambda done, total, text: print(f"[{done}/{total}] {text}"))
    print(f"Excel generado: {settings.output.resolve()}")
    print(f"Mediciones: {rows}")


if __name__ == "__main__":
    main()
