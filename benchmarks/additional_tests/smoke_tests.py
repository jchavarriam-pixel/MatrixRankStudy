"""Exercise the additional design with temporary databases, simulated interruptions and small real worker calls."""
import copy
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np
from experiment_design import default_plan,base_cases,build_base,reference,sizes,METHODS
from additional_runner import run,Stop,connect


def tiny():
    """Build a small plan for deterministic integration tests."""
    p=default_plan();p.update(repetitions=2,warmup=1)
    p['temporal'].update(shapes=[[8,10]],matrices=1,fractions=[.5],families=['gaussian'],sessions=2)
    p['fiabilidad'].update(shapes=[[8,10]],matrices=1,fractions=[.5],
        profiles=['separado','umbral_cerca'],layouts=['diagonal_permutada'],scales=[1.,1e-8,1e8])
    return p


class FakeWorker:
    calls=0
    def __init__(self,plan,environment):self.environment=environment;self.closed=False
    def start(self):
        """Start the test double without spawning a process."""
        self.environment(dict(python='test',numpy='test',scipy='test',platform='test',host='test',processor='test',numpy_config={},scipy_config={}))
    # Release the simulated worker.
    def close(self):self.closed=True
    def call(self,job,stop):
        """Simulate one worker response for the current test scenario."""
        if stop.is_set():return None
        FakeWorker.calls+=1
        A=np.load(job[0]);rank=int(np.linalg.matrix_rank(A))
        return dict(status='OK',rank=rank,ns=10000+FakeWorker.calls,error='',warmups=1)


class Confirmation(unittest.TestCase):
    def test_design_counts_and_same_base(self):
        """Verify design counts and same base."""
        counts=sizes(default_plan())
        self.assertEqual(counts['temporal']['calls'],135000)
        self.assertEqual(counts['fiabilidad']['calls'],115200)
        p=tiny();base=next(base_cases(p,'fiabilidad'));A,s=build_base(base);B,t=build_base(base)
        self.assertTrue(np.array_equal(A,B));self.assertTrue(np.array_equal(s,t))
        ref=reference(A,s,1.)
        self.assertEqual(ref['reference_status'],'SEPARADA')
        self.assertEqual(ref['numeric_rank'],base['ideal'])
        base['family']='umbral_cerca';A,s=build_base(base)
        self.assertEqual(reference(A,s,1.)['reference_status'],'FRONTERIZA')

    def test_partial_block_discard_resume_and_export(self):
        """Verify partial block discard resume and export."""
        from openpyxl import load_workbook
        with tempfile.TemporaryDirectory() as tmp:
            p=tiny();stop=Stop(tmp)
            class PauseWorker(FakeWorker):
                def call(self,job,token):
                    """Simulate one worker response for the current test scenario."""
                    result=super().call(job,token);token.event.set();return result
            result=run(p,tmp,('temporal',),stop=stop,worker_factory=PauseWorker,export=False,progress=lambda _:None)
            self.assertEqual(result['status'],'PAUSADA')
            db=connect(tmp)
            self.assertEqual(db.execute('SELECT count(*) FROM observations').fetchone()[0],0)
            self.assertEqual(db.execute("SELECT count(*) FROM events WHERE kind='BLOQUE_DESCARTADO'").fetchone()[0],1)
            db.close()
            result=run(p,tmp,('temporal','fiabilidad'),hours=20,worker_factory=FakeWorker,progress=lambda _:None)
            self.assertEqual(result['status'],'COMPLETA')
            db=connect(tmp)
            self.assertEqual(db.execute('SELECT count(*) FROM observations').fetchone()[0],80)
            self.assertEqual(db.execute("SELECT count(*) FROM cases WHERE kind='temporal'").fetchone()[0],1)
            self.assertEqual(db.execute("SELECT count(DISTINCT trial_session) FROM observations WHERE kind='temporal'").fetchone()[0],2)
            original=list(db.execute('SELECT * FROM observations ORDER BY kind,trial_session,case_id,method,repetition'));db.close()
            run(p,tmp,hours=8,worker_factory=FakeWorker,export=False,progress=lambda _:None)
            db=connect(tmp)
            self.assertEqual([tuple(r) for r in original],[tuple(r) for r in db.execute('SELECT * FROM observations ORDER BY kind,trial_session,case_id,method,repetition')]);db.close()
            workbook=load_workbook(Path(tmp)/'additional_results.xlsx',read_only=False)
            self.assertEqual(workbook['Mediciones'].max_row,81)
            self.assertIn('Escalado',workbook.sheetnames)
            self.assertEqual(len(workbook['Graficas']._charts),4)
            rows=list(workbook['Resumen'].values);headers=rows[0]
            for values in rows[1:]:
                row=dict(zip(headers,values))
                if row['kind']=='fiabilidad':self.assertEqual(row['numeric_evaluable'],1)
            workbook.close()
            changed=copy.deepcopy(p);changed['temporal']['seed']+=1
            with self.assertRaisesRegex(ValueError,'Cambió el diseño'):
                run(changed,tmp,worker_factory=FakeWorker,export=False,progress=lambda _:None)

    def test_export_all_errors(self):
        """Verify export all errors."""
        with tempfile.TemporaryDirectory() as tmp:
            p=tiny();p['temporal']['sessions']=1
            class ErrorWorker(FakeWorker):
                # Simulate one worker response for the current test scenario.
                def call(self,job,stop):return dict(status='ERROR',rank=None,ns=100,error='simulado',warmups=0)
            result=run(p,tmp,('temporal',),worker_factory=ErrorWorker,progress=lambda _:None)
            self.assertEqual(result['status'],'COMPLETA_CON_ERRORES')
            self.assertTrue((Path(tmp)/'additional_results.xlsx').exists())

    def test_actual_workers_all_selected_methods(self):
        """Verify actual workers all selected methods."""
        with tempfile.TemporaryDirectory() as tmp:
            p=tiny();p['temporal']['sessions']=1
            p['fiabilidad'].update(profiles=['separado'],scales=[1.],layouts=['densa_ortogonal'])
            result=run(p,tmp,export=False,progress=lambda _:None)
            self.assertEqual(result['status'],'COMPLETA')
            db=connect(tmp)
            self.assertEqual({r[0] for r in db.execute('SELECT DISTINCT method FROM observations')},set(METHODS))
            self.assertEqual(db.execute("SELECT count(*) FROM observations WHERE status!='OK'").fetchone()[0],0)
            self.assertEqual(db.execute('SELECT count(*) FROM observations').fetchone()[0],20)
            db.close()


if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    unittest.main(verbosity=2)
