"""Run the two additional studies. Commit all methods and repetitions for one case and session together."""
from contextlib import contextmanager
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import sys
import tempfile
import threading
import time

from diseno import ROOT, METHODS, base_cases, build_base, reference, digest, sizes, validate
from campana_nocturna import Worker, stamp


class Stop:
    """Represent cancellation requested by the interface or a signal."""
    def __init__(self, directory, hours=0):
        self.path=Path(directory)/'pausar.solicitud'
        self.deadline=time.monotonic()+hours*3600 if hours else math.inf
        self.event=threading.Event()

    def is_set(self):
        """Stop on a manual request, a pause marker or an elapsed time limit."""
        return self.event.is_set() or self.path.exists() or time.monotonic()>=self.deadline


@contextmanager
def output_lock(directory):
    """Prevent concurrent writers from using the same output directory."""
    file=open(Path(directory)/'ejecucion.lock','a+b')
    try:
        if os.name=='nt':
            import msvcrt
            file.seek(0)
            if not file.read(1):
                file.write(b'0');file.flush()
            file.seek(0);msvcrt.locking(file.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        file.close()
        raise RuntimeError('Esta carpeta ya tiene una ejecución activa.')
    try:
        yield
    finally:
        file.close()


def source_hash():
    """Identify the numerical code and additional runner used by this database."""
    paths=sorted(ROOT.glob('*.py'))+sorted(ROOT.parent.glob('*.py'))
    paths+=sorted((ROOT.parent.parent/'Programa De otro artículo').glob('*.py'))
    return hashlib.sha256(b''.join(str(p.relative_to(ROOT.parent.parent)).encode()+p.read_bytes() for p in paths)).hexdigest()


def connect(directory):
    """Open the local database and initialize the experiment schema."""
    db=sqlite3.connect(Path(directory)/'resultados_confirmacion.sqlite')
    db.row_factory=sqlite3.Row
    db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
    CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);
    CREATE TABLE IF NOT EXISTS cases(id TEXT PRIMARY KEY,base_id TEXT,kind TEXT,
      family TEXT,m INTEGER,n INTEGER,fraction REAL,layout TEXT,sample INTEGER,
      scale REAL,seed TEXT,ideal INTEGER,hash TEXT,reference_json TEXT);
    CREATE TABLE IF NOT EXISTS blocks(kind TEXT,trial_session INTEGER,case_id TEXT,
      status TEXT,error TEXT,PRIMARY KEY(kind,trial_session,case_id));
    CREATE TABLE IF NOT EXISTS observations(kind TEXT,trial_session INTEGER,case_id TEXT,
      method TEXT,repetition INTEGER,execution_order INTEGER,status TEXT,rank INTEGER,
      ns INTEGER,error TEXT,attempt INTEGER,timestamp TEXT,
      PRIMARY KEY(kind,trial_session,case_id,method,repetition));
    CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY,kind TEXT,
      trial_session INTEGER,started TEXT,ended TEXT,status TEXT,environment TEXT);
    CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,timestamp TEXT,kind TEXT,message TEXT);
    ''')
    return db


def record(db,kind,message):
    """Append an event to the additional study log."""
    db.execute('INSERT INTO events(timestamp,kind,message) VALUES(?,?,?)',(stamp(),kind,str(message)))
    db.commit()


def runtime_comparison(environment):
    """Compare recorded library settings when a main-study audit is available."""
    path=ROOT.parent.parent/'nuevo artículo del rango/analisis_25_metodos/auditoria_sqlite.json'
    if not path.exists():
        return dict(original_available=False)
    original=json.loads(path.read_text(encoding='utf-8')).get('environment',{})
    keys=('numpy','scipy','python','numpy_config','scipy_config')
    differences=[k for k in keys if original.get(k)!=environment.get(k)]
    return dict(original_available=bool(original),same_recorded_versions_and_backends=not differences,
                differences=differences)


def run(plan,directory,kinds=('temporal','fiabilidad'),hours=12,snapshot_minutes=0,
        progress=print,stop=None,worker_factory=Worker,export=True):
    """Execute requested sessions and commit only complete blocks."""
    if hours<0 or snapshot_minutes<0 or not all(map(math.isfinite,(hours,snapshot_minutes))):
        raise ValueError('Horas e intervalo de exportación deben ser finitos y no negativos.')
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
        os.environ[key]=str(plan['threads'])
    import numpy as np
    validate(plan)
    from experimento_10_matrices import method_registry
    names={n for n,_,_ in method_registry()}
    if any(METHODS[mid] not in names for part in kinds for mid in plan[part]['methods']):
        raise ValueError('Un método seleccionado no está disponible.')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    if not set(kinds)<={'temporal','fiabilidad'}:
        raise ValueError('Prueba desconocida.')
    with output_lock(directory):
        if stop is None:
            pause_file=directory/'pausar.solicitud'
            if pause_file.exists():pause_file.unlink()
            stop=Stop(directory,hours)
        db=connect(directory);worker=None;attempt=None;awake=False
        previous_handler=None
        if threading.current_thread() is threading.main_thread():
            previous_handler=signal.signal(signal.SIGINT,lambda *_: stop.event.set())
        try:
            specification=json.dumps(dict(plan=plan,sources=source_hash()),sort_keys=True)
            old=db.execute("SELECT value FROM meta WHERE key='specification'").fetchone()
            if old and old[0]!=specification:
                raise ValueError('Cambió el diseño o el código. Use otra carpeta para no mezclar resultados.')
            db.execute('INSERT OR IGNORE INTO meta VALUES(?,?)',('specification',specification))
            db.execute("UPDATE attempts SET status='INTERRUMPIDA' WHERE ended IS NULL")
            db.commit()
            (directory/'plan_utilizado.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
            if os.name=='nt':
                awake=bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            total=sum(sizes(plan)[kind]['blocks'] for kind in kinds)
            done=db.execute('SELECT count(*) FROM blocks WHERE kind IN ('+','.join('?' for _ in kinds)+')',tuple(kinds)).fetchone()[0]
            last_export=time.monotonic();last_export_done=-1

            def snapshot():
                """Export committed data to the workbook outside the measurement loop."""
                nonlocal last_export,last_export_done
                if not export:return
                if last_export_done==done:return

                if worker:worker.close()
                progress('Exportando Excel; todo bloque terminado ya está guardado en SQLite.')
                try:
                    from informe import export_results
                    result=export_results(directory)
                    record(db,'EXCEL',result);progress(str(result));last_export_done=done
                except Exception as exc:
                    record(db,'ERROR_EXCEL',repr(exc))
                    progress(f'Excel pendiente: {exc}. SQLite conserva los datos; use Exportar.')
                last_export=time.monotonic()

            with tempfile.TemporaryDirectory(prefix='confirmacion_rango_') as tmp:
                matrix_path=str(Path(tmp)/'entrada.npy')
                for kind in kinds:
                    part=plan[kind]
                    scales=[1.] if kind=='temporal' else part['scales']
                    for session in range(1,part['sessions']+1):
                        planned=sizes(plan)[kind]['matrices']
                        if db.execute('SELECT count(*) FROM blocks WHERE kind=? AND trial_session=?',(kind,session)).fetchone()[0]==planned:
                            continue
                        if stop.is_set():break
                        attempt=db.execute('INSERT INTO attempts(kind,trial_session,started,status) VALUES(?,?,?,?)',
                            (kind,session,stamp(),'EN_CURSO')).lastrowid;db.commit()

                        def environment(data):
                            """Record worker metadata and check for changes across restarts."""
                            stable={k:data.get(k) for k in ('python','numpy','scipy','platform','host','processor','numpy_config','scipy_config')}
                            encoded=json.dumps(stable,sort_keys=True,default=str)
                            saved=db.execute("SELECT value FROM meta WHERE key='environment'").fetchone()
                            if saved and saved[0]!=encoded:
                                raise RuntimeError('El entorno numérico cambió entre sesiones. Use el entorno anterior u otra carpeta.')
                            db.execute('INSERT OR IGNORE INTO meta VALUES(?,?)',('environment',encoded))
                            data['comparison_original']=runtime_comparison(data)
                            db.execute('UPDATE attempts SET environment=? WHERE id=?',(json.dumps(data,default=str),attempt));db.commit()
                            if data['comparison_original'].get('differences'):
                                progress('Entorno distinto al histórico: '+', '.join(data['comparison_original']['differences'])+
                                    '. Se comparan los finalistas dentro de esta prueba; no se mezclan tiempos antiguos.')
                            record(db,'PROCESO',json.dumps(data,default=str))

                        worker=worker_factory(plan,environment);worker.start()
                        all_bases=list(base_cases(plan,kind))
                        np.random.default_rng([part['seed'],session,987]).shuffle(all_bases)
                        for base in all_bases:
                            pending=[(scale,digest([base['base_id'],scale])) for scale in scales
                                if not db.execute('SELECT 1 FROM blocks WHERE kind=? AND trial_session=? AND case_id=?',
                                    (kind,session,digest([base['base_id'],scale]))).fetchone()]
                            if not pending:continue
                            if stop.is_set():break

                            try:
                                base_matrix,spectrum=build_base(base)
                            except Exception as exc:
                                raise RuntimeError(f'No se pudo generar {base["base_id"]}: {exc}') from exc
                            np.random.default_rng([int(base['seed']),session,654]).shuffle(pending)
                            for scale,cid in pending:
                                if stop.is_set():break
                                A=np.array(base_matrix*scale,order='F')
                                if not np.isfinite(A).all():
                                    raise ValueError(f'Entrada no finita: {cid}')
                                # Fingerprint values in column-major order to check reuse across sessions.
                                fingerprint=hashlib.sha256(A.tobytes(order='F')).hexdigest()
                                stored=db.execute('SELECT * FROM cases WHERE id=?',(cid,)).fetchone()
                                if stored:
                                    if stored['hash']!=fingerprint:
                                        raise RuntimeError('La matriz regenerada no coincide con la almacenada.')
                                else:
                                    ref={} if kind=='temporal' else reference(A,spectrum,scale)
                                    db.execute('INSERT INTO cases VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                                        (cid,base['base_id'],kind,base['family'],base['m'],base['n'],base['fraction'],
                                         base['layout'],base['sample'],scale,base['seed'],base['ideal'],fingerprint,json.dumps(ref)))
                                    db.commit()
                                if stop.is_set():break
                                np.save(matrix_path,A,allow_pickle=False)
                                del A
                                buffer=[]
                                for rep in range(1,plan['repetitions']+1):
                                    # Randomize method order reproducibly within each repetition.
                                    order=np.random.default_rng([int(base['seed']),session,rep,321]).permutation(part['methods'])
                                    for pos,mid in enumerate(order,1):
                                        result=worker.call((matrix_path,cid,f'{kind}:{session}',METHODS[str(mid)]),stop)
                                        if result is None:break
                                        buffer.append((kind,session,cid,str(mid),rep,pos,result['status'],result['rank'],
                                            result['ns'],result['error'],attempt,stamp()))
                                        if result.get('warmups'):
                                            record(db,'CALENTAMIENTO',f'{kind}/{session}/{mid}/{base["m"]}x{base["n"]}: {result["warmups"]}')
                                    if stop.is_set():break
                                if len(buffer)!=len(part['methods'])*plan['repetitions']:
                                    record(db,'BLOQUE_DESCARTADO',f'{cid}; sesión {session}; {len(buffer)} llamadas parciales descartadas')
                                    break
                                status='OK' if all(r[6]=='OK' for r in buffer) else 'CON_ERRORES'
                                with db:
                                    db.executemany('INSERT INTO observations VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',buffer)
                                    db.execute('INSERT INTO blocks VALUES(?,?,?,?,?)',(kind,session,cid,status,''))
                                done+=1
                                progress(f'[{done}/{total} bloques] {kind}, sesión {session}/{part["sessions"]}: '
                                    f'{base["family"]}, {base["m"]}x{base["n"]}, fracción {base["fraction"]}, '
                                    f'escala {scale:g}, matriz {base["sample"]}: {status}')
                                if snapshot_minutes and time.monotonic()-last_export>=snapshot_minutes*60:
                                    snapshot()
                            del base_matrix
                            if stop.is_set():break
                        worker.close();worker=None
                        status='PAUSADA' if stop.is_set() else 'COMPLETA'
                        db.execute('UPDATE attempts SET ended=?,status=? WHERE id=?',(stamp(),status,attempt));db.commit()
                        attempt=None
                        if stop.is_set():break
                        snapshot()
                    if stop.is_set():break
                remaining=total-done
                errors=db.execute("SELECT count(*) FROM blocks WHERE status!='OK'").fetchone()[0]
                status='PAUSADA' if remaining else ('COMPLETA_CON_ERRORES' if errors else 'COMPLETA')
                record(db,status,f'{done}/{total} bloques seleccionados; bloques con errores={errors}')
                snapshot()
                return dict(status=status,done=done,total=total,errors=errors)
        except BaseException as exc:
            if attempt:
                db.execute('UPDATE attempts SET ended=?,status=? WHERE id=?',(stamp(),'ERROR',attempt));db.commit()
            record(db,'ERROR',repr(exc))
            raise
        finally:
            if worker:worker.close()
            if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            if previous_handler is not None:signal.signal(signal.SIGINT,previous_handler)
            db.close()
