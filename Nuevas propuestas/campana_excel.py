"""Stream the SQLite measurement log to Excel. Split large sheets and keep per-matrix and per-call summaries separate."""
from array import array
from collections import Counter, defaultdict
from itertools import groupby
import json
import math
from pathlib import Path
import statistics
import time
import uuid
import numpy as np
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

ROW_LIMIT = 1_000_000


class Sheets:
    """Manage write-only Excel sheets and split rows before reaching the format limit."""
    def __init__(self, book, title, headers, limit=ROW_LIMIT):
        self.book, self.title, self.headers, self.limit = book, title, headers, limit
        self.index = self.row = 0
        self.new()

    def new(self):
        """Create the next worksheet and repeat its header."""
        self.index += 1
        self.sheet = self.book.create_sheet(f'{self.title} {self.index}' if self.index > 1 else self.title)
        self.sheet.freeze_panes = 'A2'
        self.sheet.sheet_view.showGridLines = False
        for i, name in enumerate(self.headers, 1):
            self.sheet.column_dimensions[get_column_letter(i)].width = min(42, max(15, len(name) + 2))
        cells = []
        for header in self.headers:
            c = WriteOnlyCell(self.sheet, header)
            c.font = Font(bold=True, color='FFFFFF')
            c.fill = PatternFill('solid', fgColor='24476A')
            cells.append(c)
        self.sheet.append(cells)
        self.row = 1

    def add(self, values):
        """Write a row and split the sheet if needed."""
        if self.row >= self.limit:
            self.finish()
            self.new()
        cells = []
        for name, value in zip(self.headers, values):
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, float) and not math.isfinite(value):
                value = None
            if isinstance(value, str):
                value = value[:32000]
            c = WriteOnlyCell(self.sheet, value)
            if isinstance(value, str):
                c.data_type = 's'
            if isinstance(value, float):
                c.number_format = '0.00%' if 'proporcion' in name else '0.000000'
            cells.append(c)
        self.sheet.append(cells)
        self.row += 1

    def finish(self):
        """Finalize the active worksheet after writing rows."""
        self.sheet.auto_filter.ref = f'A1:{get_column_letter(len(self.headers))}{self.row}'


def stats(values):
    """Compute descriptive statistics for the supplied observations."""
    if not len(values):
        return [None] * 9
    a = np.asarray(values, dtype=float)
    counts = Counter(values)
    modal, freq = counts.most_common(1)[0]
    modes = sum(n == freq for n in counts.values())
    return [float(a.mean()), float(np.median(a)), float(a.std(ddof=1)) if len(a) > 1 else None,
            float(np.quantile(a, .25)), float(np.quantile(a, .75)), float(a.min()), float(a.max()),
            modal if freq > 1 and modes == 1 else None, freq]


def matrix_rows(db, repetitions):
    """Group calls by case and estimator for per-matrix reporting."""
    sql = '''SELECT c.*,o.method,o.repetition,o.status AS measurement_status,o.rank,o.ns
             FROM cases c JOIN observations o ON c.id=o.case_id ORDER BY c.id,o.method,o.repetition'''
    for cid, case_data in groupby(db.execute(sql), lambda r: r['id']):
        block = []
        for method, rows in groupby(case_data, lambda r: r['method']):
            rows = list(rows)
            first = rows[0]
            ok = [r for r in rows if r['measurement_status'] == 'OK']
            ranks = {r['rank'] for r in ok}
            finished = len(rows) == repetitions
            valid = finished and len(ok) == repetitions
            stable = valid and len(ranks) == 1
            times = [r['ns'] / 1e9 for r in ok]
            summary = dict(stage=first['stage'], family=first['family'], m=first['m'], n=first['n'],
                           fraction=first['fraction'], sample=first['sample'], seed=first['seed'],
                           id=cid, method=method, expected=first['expected'], observed=len(rows),
                           errors=len(rows)-len(ok), valid=valid, stable=stable, finished=finished,
                           rank=next(iter(ranks)) if stable else None,
                           hit=stable and next(iter(ranks)) == first['expected'], times=stats(times),
                           speed=None, gain=None, loss=None, concordance=None)
            block.append(summary)
        baseline = next((x for x in block if x['method'] == 'NumPy matrix_rank'), None)
        for r in block:
            if baseline and baseline['stable'] and r['stable']:
                r['speed'] = baseline['times'][1] / r['times'][1] if r['times'][1] > 0 else None
                r['gain'] = int(r['hit'] and not baseline['hit'])
                r['loss'] = int(baseline['hit'] and not r['hit'])
                r['concordance'] = int(r['rank'] == baseline['rank'])
            yield r


class Aggregate:
    """Accumulate group-level timings and rank outcomes for the workbook."""
    def __init__(self):
        self.finished = self.pending = self.hits = self.failed = self.unstable = 0
        self.gains = self.losses = self.concordance = self.pairs = 0
        self.times, self.logs, self.within, self.rank_errors = array('d'), array('d'), array('d'), array('d')

    def add(self, r):
        """Accumulate the current observation in its report group."""
        if not r['finished']:
            self.pending += 1
            return
        self.finished += 1
        self.hits += r['hit']
        self.failed += not r['valid']
        self.unstable += r['valid'] and not r['stable']
        if r['valid']:
            self.times.append(r['times'][1])
            if r['times'][2] is not None:
                self.within.append(r['times'][2])
        if r['stable']:
            self.rank_errors.append(abs(r['rank'] - r['expected']))
        if r['speed'] is not None:
            self.logs.append(math.log(r['speed']))
            self.pairs += 1
            self.gains += r['gain']; self.losses += r['loss']; self.concordance += r['concordance']

    def values(self):
        """Return the accumulated statistics in report column order."""
        return [self.finished, self.pending, self.hits, self.hits/self.finished if self.finished else None,
                self.failed, self.unstable, *stats(self.times),
                statistics.mean(self.within) if self.within else None,
                self.pairs, math.exp(statistics.mean(self.logs)) if self.logs else None,
                self.gains, self.losses, self.concordance,
                (1 if self.hits > self.finished/2 else 0 if self.hits < self.finished/2 else .5) if self.finished else None,
                ('Sí' if self.hits > self.finished/2 else 'No' if self.hits < self.finished/2 else 'Empate') if self.finished else None,
                math.sqrt(self.hits*(self.finished-self.hits)/self.finished/(self.finished-1)) if self.finished>1 else None,
                statistics.mean(self.rank_errors) if self.rank_errors else None]


TIME_HEADERS = ['media_s', 'mediana_s', 'desviacion_muestral_s', 'q25_s', 'q75_s',
                'minimo_s', 'maximo_s', 'moda_unica_s', 'frecuencia_moda']
SUMMARY_HEADERS = ['matrices_completadas', 'matrices_parciales', 'aciertos_teoricos', 'proporcion_aciertos',
                   'matrices_con_error', 'rangos_inestables', *TIME_HEADERS,
                   'media_desviacion_intramatriz_s', 'pares_validos_numpy', 'G_pares_numpy',
                   'ganancias_teoricas_numpy', 'perdidas_teoricas_numpy', 'coincidencias_numpy',
                   'mediana_acierto', 'moda_acierto', 'desviacion_muestral_acierto', 'error_absoluto_medio_rango']


def export_campaign(db, output):
    """Stream the campaign database to a workbook using a temporary destination."""
    from comparador_rango_interfaz import METHOD_INFO
    from matrices_literatura import SOURCES
    output = Path(output)
    book = Workbook(write_only=True)
    panel = Sheets(book, 'Estado', ['Elemento', 'Valor'])
    stage_sheet = Sheets(book, 'Resumen etapas', ['etapa', 'metodo', *SUMMARY_HEADERS])
    family_sheet = Sheets(book, 'Por familia', ['etapa', 'familia', 'metodo', *SUMMARY_HEADERS])
    dimension_sheet = Sheets(book, 'Por dimension', ['etapa', 'filas', 'columnas', 'metodo', *SUMMARY_HEADERS])
    config_sheet = Sheets(book, 'Por configuracion', ['etapa', 'familia', 'filas', 'columnas', 'fraccion', 'metodo', *SUMMARY_HEADERS])
    matrix_sheet = Sheets(book, 'Por matriz', ['etapa','familia','filas','columnas','fraccion','indice','semilla','id_matriz','metodo',
                         'rango_teorico','repeticiones_registradas','errores','completa','todas_correctamente_ejecutadas',
                         'rango_estable','rango_devuelto','acierto_teorico',*TIME_HEADERS,'aceleracion_numpy',
                         'ganancia_numpy','perdida_numpy','coincidencia_numpy'])
    groups = [defaultdict(Aggregate) for _ in range(4)]
    db.execute('BEGIN')
    temporary = output.with_name(f'.{output.stem}.{uuid.uuid4().hex}.tmp.xlsx')
    try:
        specification = json.loads(db.execute("SELECT value FROM meta WHERE key='specification'").fetchone()[0])
        plan = specification['plan']
        for r in matrix_rows(db, plan['repetitions']):
            matrix_sheet.add([r[k] for k in ('stage','family','m','n','fraction','sample','seed','id','method','expected',
                             'observed','errors','finished','valid','stable','rank','hit')]
                             + r['times'] + [r[k] for k in ('speed','gain','loss','concordance')])
            keys = [(r['stage'],r['method']), (r['stage'],r['family'],r['method']),
                    (r['stage'],r['m'],r['n'],r['method']),
                    (r['stage'],r['family'],r['m'],r['n'],r['fraction'],r['method'])]
            for acc, key in zip(groups, keys):
                acc[key].add(r)
        charts_ranges = {}
        for index, (sheet, acc) in enumerate(zip((stage_sheet,family_sheet,dimension_sheet,config_sheet), groups)):
            for key in sorted(acc):
                sheet.add(list(key) + acc[key].values())
                if index == 0:
                    span = charts_ranges.setdefault(key[0], [sheet.row, sheet.row])
                    span[1] = sheet.row
        raw = Sheets(book, 'Mediciones', ['etapa','familia','filas','columnas','fraccion','indice','semilla','id_matriz',
                     'rango_teorico','metodo','repeticion','orden','estado','rango_devuelto','tiempo_ns',
                     'error','sesion','fecha_hora'])
        for row in db.execute('''SELECT c.stage,c.family,c.m,c.n,c.fraction,c.sample,c.seed,c.id,c.expected,
                 o.method,o.repetition,o.execution_order,o.status,o.rank,o.ns,o.error,o.session,o.timestamp
                 FROM observations o JOIN cases c ON c.id=o.case_id ORDER BY c.stage,c.id,o.method,o.repetition'''):
            raw.add(list(row))
        generated = Sheets(book, 'Matrices y exclusiones', ['id_matriz','etapa','familia','filas','columnas','fraccion',
                        'indice','semilla','rango_teorico','estado','sha256','motivo','llamadas_programadas','fuente'])
        for r in db.execute('SELECT * FROM cases ORDER BY stage,id'):
            generated.add(list(r) + [SOURCES[r['family']]])
        config = Sheets(book, 'Plan', ['Elemento', 'Valor'])
        for key, value in plan.items():
            if key != 'stages':
                config.add([key, json.dumps(value, ensure_ascii=False)])
        config.add(['SHA256 fuentes', specification['sources']])
        for s in plan['stages']:
            for key, value in s.items():
                config.add([f'{s["name"]}: {key}', json.dumps(value, ensure_ascii=False)])
        info = Sheets(book, 'Metodos', ['Método','Grupo','Núcleo','BLAS','Descripción'])
        for name in dict.fromkeys(n for stage in plan['stages'] for n in stage['methods']):
            info.add([name, *METHOD_INFO.get(name, ('Control','LUP externo','Mixto','Código externo conservado.'))])
        sessions = Sheets(book, 'Sesiones', ['id','inicio','final','estado','entorno'])
        for r in db.execute('SELECT * FROM sessions'):
            sessions.add(list(r))
        events = Sheets(book, 'Eventos', ['id','fecha_hora','tipo','mensaje'])
        for r in db.execute('SELECT * FROM events'):
            events.add(list(r))
        from campana_nocturna import estimate
        planned_matrices, planned_calls = estimate(plan)
        counts = dict(db.execute('SELECT status,count(*) FROM observations GROUP BY status'))
        excluded = db.execute("SELECT count(*) FROM cases WHERE status!='OK'").fetchone()[0]
        for key, value in [('Fecha de instantánea',time.strftime('%Y-%m-%d %H:%M:%S')),
                           ('Matrices programadas',planned_matrices), ('Llamadas programadas',planned_calls),
                           ('Llamadas registradas',sum(counts.values())), ('Matrices excluidas',excluded),
                           ('Último estado',db.execute('SELECT status FROM sessions ORDER BY id DESC LIMIT 1').fetchone()[0]),
                           ('Base reanudable',str(output.with_suffix('.sqlite')))]:
            panel.add([key,value])
        for key, value in counts.items():
            panel.add([f'Llamadas {key}',value])
        notes = Sheets(book, 'Lectura e interpretacion', ['Tema','Definición'])
        explanations = [
            ('Unidad experimental','Una matriz distinta. Las repeticiones temporales NO aumentan el número de matrices para los aciertos.'),
            ('Tiempos por matriz','Media, mediana, desviación muestral, cuartiles y extremos de llamadas OK. Una fila parcial puede tener tiempos, pero no contribuye al resumen.'),
            ('Tiempos de resúmenes','Estadísticos de las medianas por matriz con todas las repeticiones OK. Se distinguen dispersión entre matrices y media de desviaciones intramatriz.'),
            ('Aciertos','Una matriz acierta si todas sus repeticiones terminaron OK y devolvieron el rango teórico. El denominador son matrices con todas sus llamadas registradas; errores y timeouts cuentan como no acierto.'),
            ('Parciales','Matrices con repeticiones aún pendientes: no entran en porcentajes ni tiempos agregados. Se reanudan las llamadas pendientes.'),
            ('Moda','Se informa sólo una moda única con frecuencia mayor que uno; vacío significa ausencia de moda única, no cero.'),
            ('Pares NumPy','Sólo matrices con todas las repeticiones OK y rango estable en ambos métodos. Se muestra el número de pares para no ocultar cobertura.'),
            ('G pares NumPy','Media geométrica de mediana_numpy/mediana_metodo sobre matrices emparejadas. Mayor que uno indica menor tiempo. No es el cociente de tiempos totales ni el G por configuración del artículo anterior.'),
            ('Ganancias y pérdidas','Comparan recuperación del rango teórico en pares válidos; coincidencia compara los enteros devueltos. Igualar NumPy y recuperar el rango algebraico son criterios distintos.'),
            ('Errores y exclusiones','Entradas no finitas o fallos del generador se excluyen para todos antes del cronómetro. Errores/timeouts del método sobre entradas válidas quedan registrados, no se descartan silenciosamente.'),
            ('Cronómetro','Dentro del proceso numérico: solamente llamada al estimador y conversión del resultado a entero. Generación, transporte, copia externa, calentamiento, registro y exportación quedan fuera. Copias internas sí están incluidas.'),
            ('Límite temporal','El tiempo límite empieza al entrar al estimador. La preparación tiene otro límite, registrado como PREPARACION_TIMEOUT. Los timeouts no se sustituyen por tiempos de éxito.'),
            ('Calentamiento','Por etapa, método y dimensión, al primer uso de cada proceso. Se repite tras reanudación o reinicio. Los tamaños de trabajo dependen también de las rutas numéricas utilizadas.'),
            ('Hilos','Se establecen variables de entorno BLAS antes de iniciar el proceso. El número solicitado queda en el plan; las bibliotecas y versiones disponibles quedan en Sesiones.'),
            ('Etapas','Semillas independientes por nombre de etapa. Confirmación evalúa una selección fijada antes de sus resultados; no hay ajuste ni selección automática de ganadores.'),
            ('Fracciones','Sólo se repiten en familias con rango prescrito. En las demás se registra 1.0 una vez; no se cuadruplican matrices por un parámetro que no utilizan.'),
            ('Familias estructuradas','Permutar filas y columnas conserva el espectro; múltiples permutaciones no implican múltiples estructuras espectrales independientes.'),
            ('Alcance','No se estima significancia ni un intervalo de confianza universal a partir de repeticiones correlacionadas. Las conclusiones requieren examinar configuración, errores, dispersión y separación espectral.'),
            ('Reanudar','Conservar SQLite y plan.json. Mismos archivos de código, configuración y entorno. Las semillas y SHA256 verifican que una matriz parcialmente medida se regenere igual.'),
            ('Excel grande','Las hojas se dividen antes de un millón de filas. Todos los datos se conservan. Los gráficos resumen por etapa; el detalle por familia, tamaño y rango está en sus hojas.'),
        ]
        for pair in explanations:
            notes.add(pair)
        for i, (stage, (first,last)) in enumerate(charts_ranges.items()):
            for offset, (column,title) in enumerate([(10,'Tiempo mediano entre matrices (s)'),(6,'Proporción de aciertos teóricos'),
                                                   (3 + SUMMARY_HEADERS.index('G_pares_numpy'),'Aceleración geométrica emparejada vs NumPy')]):
                chart = BarChart()
                chart.type = 'bar'; chart.title = f'{stage}: {title}'
                chart.width, chart.height = 25, 13
                chart.add_data(Reference(stage_sheet.sheet,min_col=column,min_row=first,max_row=last),titles_from_data=False)
                chart.set_categories(Reference(stage_sheet.sheet,min_col=2,min_row=first,max_row=last))
                chart.legend = None
                panel.sheet.add_chart(chart, f'D{2 + i*82 + offset*27}')
        for sheet in (panel,stage_sheet,family_sheet,dimension_sheet,config_sheet,matrix_sheet,raw,generated,config,info,sessions,events,notes):
            sheet.finish()
        book.save(temporary)
        try:
            temporary.replace(output)
            return str(output)
        except PermissionError:
            alternative = output.with_name(f'{output.stem}_instantanea_{time.strftime("%Y%m%d_%H%M%S")}.xlsx')
            temporary.replace(alternative)
            return str(alternative)
    finally:
        db.rollback()
        if temporary.exists():
            temporary.unlink()
