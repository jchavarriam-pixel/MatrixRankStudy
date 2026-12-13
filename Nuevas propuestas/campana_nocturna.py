"""Coordinate restartable benchmarks. A spawned worker measures estimators, while the parent owns the database and checkpoint policy."""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sqlite3
import sys
import tempfile
import threading
import time

SCHEMA = 1
BASE_SHAPES = [(m, n) for m in (50, 150, 400, 750) for n in (50, 150, 400, 750)]
LARGE_SHAPES = [(1000, 1000), (1500, 1500), (2000, 2000), (250, 1000),
                (1000, 250), (500, 2000), (2000, 500)]


def normalize_external_lup_names(plan):
    """Map historical LUP names to one stable database key without mutating the plan."""
    from comparar_algoritmos import EXTERNAL_LUP_LEGACY_NAMES, EXTERNAL_LUP_NAME

    normalized = json.loads(json.dumps(plan))
    for stage in normalized.get('stages', []):
        stage['methods'] = [
            EXTERNAL_LUP_NAME if name in EXTERNAL_LUP_LEGACY_NAMES else name
            for name in stage.get('methods', [])
        ]
    return normalized


def sources_hash():
    """Fingerprint the local sources to prevent resuming with changed code."""
    root = Path(__file__).parent
    paths = sorted(root.glob('*.py')) + sorted((root.parent / 'Programa De otro artículo').glob('*.py*'))
    return hashlib.sha256(b''.join(p.name.encode() + p.read_bytes() for p in paths)).hexdigest()


def default_plan(methods, families):
    """Return the default design. Use the distributed JSON for replication."""
    return dict(seed=20260911, repetitions=5, warmup=2, threads=1,
                timeout_seconds=120, snapshot_minutes=60, prevent_sleep=True, max_hours=8,
                stages=[dict(name=name, matrices=count, shapes=shapes,
                             fractions=[.1, .5, .9, 1.], methods=list(methods),
                             families=[f for f in families if name != 'Escalabilidad' or f != 'pascal'])
                        for name, count, shapes in [('Exploracion', 20, BASE_SHAPES),
                                                    ('Principal', 50, BASE_SHAPES),
                                                    ('Confirmacion', 100, BASE_SHAPES),
                                                    ('Escalabilidad', 30, LARGE_SHAPES)]])


def validate_plan(plan, names):
    """Reject invalid campaign settings before starting a numerical worker."""
    from matrices_literatura import FAMILIES
    if not plan['stages'] or plan['seed'] < 0:
        raise ValueError('Seleccione etapas y una semilla no negativa.')
    for key in ('repetitions', 'threads'):
        if plan[key] < 1:
            raise ValueError(f'{key} debe ser positivo.')
    if any(not math.isfinite(float(plan.get(k,0))) for k in ('timeout_seconds','snapshot_minutes','max_hours')):
        raise ValueError('Los tiempos configurados deben ser finitos.')
    if plan.get('max_hours',0) < 0:
        raise ValueError('El límite de horas no puede ser negativo.')
    if plan['warmup'] < 0 or plan['timeout_seconds'] <= 0 or plan['snapshot_minutes'] < 0:
        raise ValueError('Calentamientos/intervalo no negativos y límite de llamada positivo.')
    if len({s['name'] for s in plan['stages']}) != len(plan['stages']):
        raise ValueError('Los nombres de etapas deben ser únicos.')
    for s in plan['stages']:
        if s['matrices'] < 1 or not s['shapes'] or not s['families'] or not s['methods'] or not s['fractions']:
            raise ValueError('Cada etapa necesita matrices, tamaños, fracciones, familias y métodos.')
        if len(set(s['methods'])) != len(s['methods']) or len(set(s['families'])) != len(s['families']):
            raise ValueError('Métodos y familias duplicados.')
        from comparar_algoritmos import EXTERNAL_LUP_LEGACY_NAMES
        accepted_methods = set(names) | EXTERNAL_LUP_LEGACY_NAMES
        if set(s['methods']) - accepted_methods or set(s['families']) - set(FAMILIES):
            raise ValueError('Método o familia desconocidos.')
        if any(m < 1 or n < 1 for m, n in s['shapes']) or any(not 0 < f <= 1 for f in s['fractions']):
            raise ValueError('Dimensiones positivas y fracciones en (0,1].')


def cases(plan):
    """Derive case IDs and 64-bit seeds independently of method order and restart history."""
    import numpy as np
    from matrices_literatura import RANK_PARAMETER_FAMILIES
    for stage_index, stage in enumerate(plan['stages']):
        for m, n in dict.fromkeys(map(tuple, stage['shapes'])):
            for family in stage['families']:
                fractions = list(dict.fromkeys(stage['fractions'])) if family in RANK_PARAMETER_FAMILIES else [1.]
                for fraction in fractions:
                    for index in range(1, stage['matrices'] + 1):
                        identity = json.dumps([stage['name'], family, m, n, fraction, index], ensure_ascii=False)
                        digest = hashlib.sha256(identity.encode()).digest()

                        # Use two words to retain 64 bits of case-specific entropy.
                        words = np.random.SeedSequence([plan['seed'], *np.frombuffer(digest[:16], dtype='<u4')]).generate_state(2)
                        seed = int(words[0]) | (int(words[1]) << 32)
                        yield dict(id=digest.hex(), stage=stage['name'], stage_index=stage_index,
                                   family=family, m=m, n=n, fraction=fraction, sample=index,
                                   seed=str(seed), expected=max(1, min(min(m, n), round(fraction * min(m, n)))),
                                   methods=stage['methods'])


def estimate(plan):
    """Count requested matrices and timed calls before any exclusions."""
    from matrices_literatura import RANK_PARAMETER_FAMILIES
    matrices = calls = 0
    for s in plan['stages']:
        count = len(set(map(tuple, s['shapes']))) * s['matrices'] * sum(
            len(set(s['fractions'])) if f in RANK_PARAMETER_FAMILIES else 1 for f in s['families'])
        matrices += count
        calls += count * len(s['methods']) * plan['repetitions']
    return matrices, calls


def worker_loop(pipe, warmup):
    """Load, copy and warm up outside the measured estimator call."""
    try:
        import numpy as np
        import scipy
        from experimento_10_matrices import method_registry
        methods = {name: f for name, _, f in method_registry()}

        from comparar_algoritmos import EXTERNAL_LUP_LEGACY_NAMES, EXTERNAL_LUP_NAME
        for alias in EXTERNAL_LUP_LEGACY_NAMES:
            methods[alias] = methods[EXTERNAL_LUP_NAME]
        pipe.send(dict(ready=True, numpy=np.__version__, scipy=scipy.__version__,
                       python=sys.version, platform=platform.platform(), processor=platform.processor(),
                       host=platform.node(), process_id=os.getpid(), logical_cpus=os.cpu_count(), timezone=time.tzname,
                       requested_thread_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},
                       numpy_config=getattr(np.__config__, 'CONFIG', {}),
                       scipy_config=getattr(scipy.__config__, 'CONFIG', {}),
                       clock_resolution=time.get_clock_info('perf_counter').resolution))
        previous, A, warmed = None, None, set()
        while True:
            job = pipe.recv()
            if job is None:
                break
            path, case_id, stage, method = job
            warm_count = 0
            try:
                if previous != case_id:
                    A = np.load(path, allow_pickle=False)
                    previous = case_id
                f = methods[method]
                key = (stage, method, A.shape)
                # Warm each method once per stage and shape in this worker.
                if key not in warmed:
                    for _ in range(warmup):
                        f(A.copy(order='F'))
                        warm_count += 1
                    warmed.add(key)
                X = A.copy(order='F')

                pipe.send({'running': True})
                # Only the estimator call belongs inside this interval.
                start = time.perf_counter_ns()
                try:
                    rank = int(f(X))
                except Exception as exc:
                    pipe.send(dict(status='ERROR', rank=None, ns=time.perf_counter_ns() - start,
                                   error=f'{type(exc).__name__}: {exc}', warmups=warm_count))
                else:
                    pipe.send(dict(status='OK', rank=rank, ns=time.perf_counter_ns() - start, error='', warmups=warm_count))
            except Exception as exc:
                pipe.send(dict(status='PREPARACION_ERROR', rank=None, ns=None,
                               error=f'{type(exc).__name__}: {exc}'))
    except BaseException as exc:
        try:
            pipe.send({'startup_error': f'{type(exc).__name__}: {exc}'})
        except (OSError, EOFError):
            pass
    finally:
        pipe.close()


class Worker:
    """Manage the numerical subprocess and enforce the per-call timeout."""
    def __init__(self, plan, on_environment):
        self.plan, self.on_environment = plan, on_environment
        self.process = self.pipe = None

    def close(self):
        """Release resources owned by this component."""
        if self.process:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join()
            self.process.close()
            self.pipe.close()
            self.process = self.pipe = None

    def start(self):
        """Spawn a worker with the requested BLAS thread limits and restore the parent environment."""
        ctx = mp.get_context('spawn')
        self.pipe, child = ctx.Pipe()
        keys = ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
                'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
        previous = {k: os.environ.get(k) for k in keys}
        try:
            for k in keys:
                os.environ[k] = str(self.plan['threads'])
            self.process = ctx.Process(target=worker_loop, args=(child, self.plan['warmup']), daemon=True)
            self.process.start()
        finally:
            for k, value in previous.items():
                if value is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = value
            child.close()
        if not self.pipe.poll(60):
            self.close()
            raise RuntimeError('El proceso numérico no pudo iniciarse en 60 s.')
        response = self.pipe.recv()
        if not response.get('ready'):
            self.close()
            raise RuntimeError(str(response))
        self.on_environment(response)

    def call(self, job, stop):
        """Send one job and separate preparation failures from timed call failures."""
        if stop.is_set():
            return None
        if self.process is None:
            self.start()
        self.pipe.send(job)
        phase = 'PREPARACION_TIMEOUT'
        deadline = time.monotonic() + max(60, self.plan['timeout_seconds'] * (self.plan['warmup'] + 1))
        while True:
            if stop.is_set():
                self.close()
                return None
            if self.pipe.poll(.1):
                try:
                    result = self.pipe.recv()
                except (EOFError, OSError):
                    result = dict(status='CRASH', rank=None, ns=None, error='El proceso numérico terminó inesperadamente.')
                if result.get('running'):
                    phase = 'TIMEOUT'
                    deadline = time.monotonic() + self.plan['timeout_seconds']
                    continue
                if 'status' not in result:
                    result = dict(status='CRASH', rank=None, ns=None, error=str(result))
                if result['status'] == 'OK' and result['ns'] > self.plan['timeout_seconds'] * 1e9:
                    result = dict(status='TIMEOUT', rank=None, ns=result['ns'], error='La duración medida excedió el límite; proceso reiniciado.')
                    self.close()
                if result['status'] == 'CRASH':
                    self.close()
                return result
            if time.monotonic() > deadline:
                self.close()
                return dict(status=phase, rank=None, ns=None, error='Tiempo límite excedido; proceso reiniciado.')


def connect(path):
    """Open the local database and initialize the experiment schema."""
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript('''
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS cases(
          id TEXT PRIMARY KEY, stage TEXT, family TEXT, m INTEGER, n INTEGER,
          fraction REAL, sample INTEGER, seed TEXT, expected INTEGER,
          status TEXT, hash TEXT, error TEXT, planned INTEGER);
        CREATE TABLE IF NOT EXISTS observations(
          case_id TEXT, method TEXT, repetition INTEGER, execution_order INTEGER,
          status TEXT, rank INTEGER, ns INTEGER, error TEXT, session INTEGER, timestamp TEXT,
          PRIMARY KEY(case_id,method,repetition));
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, timestamp TEXT, kind TEXT, message TEXT);
        CREATE TABLE IF NOT EXISTS sessions(id INTEGER PRIMARY KEY, started TEXT, ended TEXT,
          status TEXT, environment TEXT);
    ''')
    return db


def stamp():
    """Create the timestamp used in the run log."""
    return time.strftime('%Y-%m-%d %H:%M:%S')


def event(db, kind, message):
    """Append a campaign event for later inspection."""
    db.execute('INSERT INTO events(timestamp,kind,message) VALUES(?,?,?)', (stamp(), kind, str(message)))
    db.commit()


def run_campaign(plan, output, progress=lambda *args: None, stop=None):
    """Resume from committed cases, timing each method on a private matrix copy."""
    import numpy as np
    from experimento_10_matrices import method_registry, make_trial_matrix
    from campana_excel import export_campaign
    plan = normalize_external_lup_names(plan)
    stop = stop or threading.Event()
    output = Path(output).resolve()
    if output.suffix.lower() != '.xlsx':
        raise ValueError('La salida debe terminar en .xlsx.')
    output.parent.mkdir(parents=True, exist_ok=True)
    names = [name for name, _, _ in method_registry()]
    validate_plan(plan, names)

    lock = open(output.with_suffix('.lock'), 'a+b')
    try:
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            if lock.read(1) == b'':
                lock.write(b'0'); lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        raise RuntimeError('Ya hay una campaña usando este archivo de salida.')
    db = connect(output.with_suffix('.sqlite'))
    worker = None
    session = None
    keep_awake = False
    try:
        specification = json.dumps(dict(schema=SCHEMA, plan=plan, sources=sources_hash()), sort_keys=True)
        previous = db.execute("SELECT value FROM meta WHERE key='specification'").fetchone()
        if previous and previous[0] != specification:
            raise ValueError('Configuración o código distintos al registro existente. Use otro archivo de salida.')
        if not previous and output.exists():
            raise ValueError('El Excel ya existe sin registro de esta campaña. Elija un nombre nuevo.')
        db.execute('INSERT OR IGNORE INTO meta VALUES(?,?)', ('specification', specification))
        db.execute("UPDATE sessions SET status='INTERRUMPIDA' WHERE ended IS NULL")
        session = db.execute('INSERT INTO sessions(started,status) VALUES(?,?)', (stamp(), 'EN_CURSO')).lastrowid
        db.commit()
        output.with_suffix('.plan.json').write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding='utf-8')
        if os.name == 'nt' and plan.get('prevent_sleep'):
            keep_awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        def environment(data):
            """Record worker metadata and check for changes across restarts."""
            stable = {k: data[k] for k in ('numpy', 'scipy', 'python', 'platform', 'host', 'processor', 'logical_cpus', 'numpy_config', 'scipy_config')}
            value = json.dumps(stable, sort_keys=True, default=str)
            old = db.execute("SELECT value FROM meta WHERE key='environment'").fetchone()
            if old and old[0] != value:
                raise RuntimeError('El entorno numérico cambió. Reanude en el entorno original o use otra salida.')
            db.execute('INSERT OR IGNORE INTO meta VALUES(?,?)', ('environment', value))
            db.execute('UPDATE sessions SET environment=? WHERE id=?',
                       (json.dumps(data, default=str), session))
            db.commit()
            event(db, 'PROCESO_NUMERICO', json.dumps(data, default=str))
        worker = Worker(plan, environment)
        worker.start()
        total = estimate(plan)[1]
        done = db.execute('SELECT count(*) FROM observations').fetchone()[0]
        done += db.execute("SELECT coalesce(sum(planned),0) FROM cases WHERE status!='OK'").fetchone()[0]
        start_done, start_time = done, time.monotonic()
        last_export = time.monotonic()
        last_excel, last_export_error = None, ''
        event(db, 'INICIO', f'Sesión {session}; {done}/{total} llamadas resueltas; hilos solicitados={plan["threads"]}')
        def snapshot():
            """Export committed data to the workbook outside the measurement loop."""
            nonlocal last_excel, last_export_error
            progress(done, total, 'Generando Excel; el avance numérico ya está guardado.')
            try:
                saved = export_campaign(db, output)
                last_excel, last_export_error = saved, ''
                event(db, 'EXCEL', saved)
            except Exception as exc:
                last_export_error = str(exc)
                event(db, 'EXCEL_ERROR', f'{type(exc).__name__}: {exc}; el registro SQLite conserva el avance.')
                progress(done, total, f'No se pudo exportar Excel: {exc}. Avance conservado en SQLite.')
        with tempfile.TemporaryDirectory(prefix='rank_campana_') as folder:
            matrix_file = str(Path(folder) / 'entrada.npy')
            last_stage = None
            for case in cases(plan):
                if plan.get('max_hours') and time.monotonic() - start_time >= plan['max_hours'] * 3600:
                    stop.set()
                if stop.is_set():
                    break
                cid = case['id']
                if last_stage is not None and last_stage != case['stage'] and done > start_done:
                    snapshot(); last_export = time.monotonic()
                last_stage = case['stage']
                stored = db.execute('SELECT * FROM cases WHERE id=?', (cid,)).fetchone()
                completed = {(r[0], r[1]) for r in db.execute('SELECT method,repetition FROM observations WHERE case_id=?', (cid,))}
                planned = len(case['methods']) * plan['repetitions']
                if stored and (stored['status'] != 'OK' or len(completed) == planned):
                    continue
                try:
                    if case['family'] == 'pascal' and math.comb(case['m'] + case['n'] - 2, case['m'] - 1) > sys.float_info.max:
                        raise ValueError('La construcción Pascal excede float64; exclusión previa común a todos los métodos.')
                    with np.errstate(over='ignore', invalid='ignore'):
                        A = make_trial_matrix(case['family'], case['m'], case['n'], case['expected'], int(case['seed']))
                    if not np.isfinite(A).all():
                        raise ValueError('Entrada no finita: excluida para todos los métodos, fuera del cronómetro.')
                    fingerprint = hashlib.sha256(A.tobytes(order='F')).hexdigest()
                except Exception as exc:
                    if stored:
                        raise RuntimeError('No se pudo regenerar una matriz de una sesión anterior.') from exc
                    error = f'{type(exc).__name__}: {exc}'
                    db.execute('INSERT INTO cases VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                               (cid,case['stage'],case['family'],case['m'],case['n'],case['fraction'],case['sample'],case['seed'],case['expected'],'EXCLUIDA','',error,planned))
                    event(db, 'EXCLUSION', f'{cid}: {error}')
                    done += planned
                    progress(done, total, f'Excluida {case["family"]} {case["m"]}x{case["n"]}: {error}')
                    continue
                if stored and stored['hash'] != fingerprint:
                    raise RuntimeError('La matriz regenerada no coincide con su huella original.')
                db.execute('INSERT OR IGNORE INTO cases VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                           (cid,case['stage'],case['family'],case['m'],case['n'],case['fraction'],case['sample'],case['seed'],case['expected'],'OK',fingerprint,'',planned))
                db.commit()
                np.save(matrix_file, A, allow_pickle=False)
                del A
                for repetition in range(1, plan['repetitions'] + 1):
                    order = np.random.default_rng(np.random.SeedSequence([int(case['seed']), repetition, 123])).permutation(case['methods'])
                    for position, name in enumerate(order, 1):
                        name = str(name)
                        if (name, repetition) in completed:
                            continue
                        if plan.get('max_hours') and time.monotonic() - start_time >= plan['max_hours'] * 3600:
                            stop.set()
                        result = worker.call((matrix_file, cid, case['stage'], name), stop)
                        if result is None:
                            break
                        if result.get('warmups'):
                            event(db, 'CALENTAMIENTO', f'{cid}; {name}; {result["warmups"]} llamadas fuera del cronómetro')
                        db.execute('INSERT INTO observations VALUES(?,?,?,?,?,?,?,?,?,?)',
                                   (cid,name,repetition,position,result['status'],result['rank'],result['ns'],result['error'],session,stamp()))
                        db.commit()
                        done += 1
                        elapsed = time.monotonic() - start_time
                        eta = elapsed * (total - done) / max(1, done - start_done)
                        progress(done, total, f'{case["stage"]}: {case["family"]} {case["m"]}x{case["n"]}, rango {case["fraction"]:g}, '
                                 f'matriz {case["sample"]}, repetición {repetition}: {name} [{result["status"]}]. ETA orientativa {eta/3600:.1f} h')
                    if stop.is_set():
                        break
                if plan['snapshot_minutes'] and time.monotonic() - last_export >= 60 * plan['snapshot_minutes']:
                    snapshot(); last_export = time.monotonic()
            status = 'COMPLETA' if done == total else 'PAUSADA'
            db.execute('UPDATE sessions SET ended=?,status=? WHERE id=?', (stamp(), status, session)); db.commit()
            event(db, status, f'{done}/{total} llamadas resueltas; incluye exclusiones.')
            worker.close()
            snapshot()
            return dict(status=status, done=done, total=total, database=str(output.with_suffix('.sqlite')),
                        excel=last_excel, export_error=last_export_error)
    except BaseException as exc:
        if session:
            db.execute('UPDATE sessions SET ended=?,status=? WHERE id=?', (stamp(), 'ERROR', session)); db.commit()
            event(db, 'ERROR', str(exc))
            try:
                export_campaign(db, output)
            except Exception as export_exc:
                event(db, 'EXCEL_ERROR', str(export_exc))
        raise
    finally:
        if worker:
            worker.close()
        if keep_awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        db.close()
        lock.close()


def main():
    """Parse the requested operation and dispatch it outside the timed region."""
    parser = argparse.ArgumentParser(description='Ejecutar/reanudar una campaña nocturna desde un plan JSON.')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--export-only', action='store_true')
    args = parser.parse_args()
    if args.export_only:
        from campana_excel import export_campaign
        if not args.output.with_suffix('.sqlite').exists():
            parser.error('No existe el registro SQLite.')
        db = connect(args.output.with_suffix('.sqlite'))
        try:
            print(export_campaign(db, args.output))
        finally:
            db.close()
    else:
        plan = json.loads(args.plan.read_text(encoding='utf-8'))
        print(run_campaign(plan, args.output, lambda d,t,s: print(f'[{d}/{t}] {s}', flush=True)))


if __name__ == '__main__':
    mp.freeze_support()
    main()
