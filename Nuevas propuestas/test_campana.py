"""Test persistence, timing failures, cancellation and workbook export with small temporary campaigns."""
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch
import numpy as np
from openpyxl import load_workbook, Workbook
from campana_nocturna import run_campaign, cases, estimate, default_plan, connect
from campana_excel import matrix_rows, Sheets


def plan():
    """Construct a small reproducible plan for checkpoint tests."""
    p = default_plan(['NumPy matrix_rank','RankQR GEQP3'], ['gaussian','random_gaussian_full'])
    p.update(repetitions=2,warmup=1,snapshot_minutes=0,prevent_sleep=False,max_hours=0)
    p['stages'] = [dict(name='Principal',matrices=2,shapes=[(5,7)],fractions=[.5,1.],
                        methods=['NumPy matrix_rank','RankQR GEQP3'],families=['gaussian','random_gaussian_full'])]
    return p


class Campaign(unittest.TestCase):
    def test_seed_pairing_and_nonparameter_families(self):
        """Verify seed pairing and nonparameter families."""
        p=plan(); rows=list(cases(p))
        self.assertEqual(estimate(p),(6,24))
        self.assertEqual(len(rows),6)
        p['stages'][0]['methods'].reverse()
        self.assertEqual([r['seed'] for r in rows],[r['seed'] for r in cases(p)])
        p['stages'][0]['name']='Confirmacion'
        self.assertTrue(set(r['seed'] for r in rows).isdisjoint(r['seed'] for r in cases(p)))

    def test_pause_resume_and_excel(self):
        """Verify pause resume and excel."""
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/'test.xlsx';p=plan();stop=threading.Event()
            def progress(done,total,text):
                """Relay progress without changing the measured call."""
                if done>=1:stop.set()
            result=run_campaign(p,output,progress,stop)
            self.assertEqual(result['status'],'PAUSADA')
            db=connect(output.with_suffix('.sqlite'))
            original=tuple(db.execute('SELECT * FROM observations').fetchone())
            self.assertEqual(len(list(matrix_rows(db,2))),1)
            db.close()
            result=run_campaign(p,output)
            self.assertEqual(result['status'],'COMPLETA')
            db=connect(output.with_suffix('.sqlite'))
            self.assertEqual(db.execute('SELECT count(*) FROM observations').fetchone()[0],24)
            self.assertEqual(tuple(db.execute('SELECT * FROM observations WHERE case_id=? AND method=? AND repetition=?',original[:3]).fetchone()),original)
            self.assertEqual(db.execute("SELECT count(*) FROM observations WHERE status!='OK'").fetchone()[0],0)
            db.close()
            wb=load_workbook(output,read_only=False)
            self.assertEqual(wb['Mediciones'].max_row,25)
            self.assertEqual(wb['Por matriz'].max_row,13)
            headers=[c.value for c in wb['Resumen etapas'][1]]
            for row in wb['Resumen etapas'].iter_rows(min_row=2,values_only=True):
                r=dict(zip(headers,row));self.assertEqual(r['matrices_completadas'],6)
                self.assertEqual(r['aciertos_teoricos'],6)
            self.assertEqual(len(wb['Estado']._charts),3)
            wb.close()

            self.assertEqual(run_campaign(p,output)['done'],24)
            changed=plan();changed['seed']+=1
            with self.assertRaises(ValueError):run_campaign(changed,output)

    def test_invalid_input_is_excluded_for_every_method(self):
        """Verify invalid input is excluded for every method."""
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/'invalid.xlsx';p=plan()
            with patch('experimento_10_matrices.make_trial_matrix',return_value=np.full((5,7),np.nan)):
                result=run_campaign(p,output)
            self.assertEqual(result['done'],24)
            db=connect(output.with_suffix('.sqlite'))
            self.assertEqual(db.execute('SELECT count(*) FROM observations').fetchone()[0],0)
            self.assertEqual(db.execute("SELECT count(*) FROM cases WHERE status='EXCLUIDA'").fetchone()[0],6)
            db.close()
            self.assertTrue(output.exists())

    def test_timeout_continues_and_records_failures(self):
        """Verify timeout continues and records failures."""
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/'timeout.xlsx';p=plan()
            p.update(timeout_seconds=1e-9,repetitions=1,warmup=0)
            p['stages'][0].update(matrices=1,families=['gaussian'],fractions=[1.],methods=['NumPy matrix_rank'])
            result=run_campaign(p,output)
            self.assertEqual(result['status'],'COMPLETA')
            db=connect(output.with_suffix('.sqlite'))
            self.assertEqual(db.execute('SELECT status FROM observations').fetchone()[0],'TIMEOUT')
            db.close()

    def test_sheet_splitting_preserves_rows(self):
        """Verify sheet splitting preserves rows."""
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/'split.xlsx';wb=Workbook(write_only=True)
            writer=Sheets(wb,'Datos',['id'],limit=4)
            for i in range(8):writer.add([i])
            writer.finish();wb.save(output)
            wb=load_workbook(output,read_only=True)
            values=[r[0] for ws in wb for r in ws.iter_rows(min_row=2,values_only=True)]
            self.assertEqual(values,list(range(8)));self.assertEqual(len(wb.sheetnames),3)
            wb.close()

    def test_export_failure_preserves_database(self):
        """Verify export failure preserves database."""
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/'export_error.xlsx';p=plan()
            with patch('campana_excel.export_campaign',side_effect=PermissionError('Archivo bloqueado')):
                result=run_campaign(p,output)
            self.assertEqual(result['status'],'COMPLETA')
            self.assertIn('bloqueado',result['export_error'])
            db=connect(output.with_suffix('.sqlite'))
            self.assertEqual(db.execute('SELECT count(*) FROM observations').fetchone()[0],24)
            self.assertGreater(db.execute("SELECT count(*) FROM events WHERE kind='EXCEL_ERROR'").fetchone()[0],0)
            db.close()

    def test_locked_excel_uses_alternative_snapshot(self):
        """Verify locked excel uses alternative snapshot."""
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/'locked.xlsx';p=plan()
            original_replace=Path.replace
            def replace(source,target):
                """Simulate a workbook destination that is locked by another program."""
                if target==output:
                    raise PermissionError('Excel abierto')
                return original_replace(source,target)
            with patch.object(Path,'replace',replace):
                result=run_campaign(p,output)
            self.assertNotEqual(result['excel'],str(output))
            self.assertTrue(Path(result['excel']).exists())
            self.assertEqual(result['export_error'],'')


if __name__=='__main__':
    unittest.main()
