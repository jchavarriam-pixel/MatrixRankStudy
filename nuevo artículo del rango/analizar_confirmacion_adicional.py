"""Audit the additional SQLite data against the exported workbook and compute ideal and spectral agreement separately."""
from pathlib import Path
import json
import sqlite3
import hashlib
from ejecutar_analisis_estable import configure
configure()
import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'Nuevas propuestas/Confirmacion adicional/Resultados'
OUT=ROOT/'analisis_confirmacion_adicional'
OUT.mkdir(exist_ok=True)
db=sqlite3.connect((SOURCE/'resultados_confirmacion.sqlite').as_uri()+'?mode=ro',uri=True)
assert db.execute('PRAGMA quick_check').fetchone()[0]=='ok'
c=pd.read_sql_query('SELECT * FROM cases',db)
o=pd.read_sql_query('SELECT * FROM observations',db)
b=pd.read_sql_query('SELECT * FROM blocks',db)
a=pd.read_sql_query('SELECT * FROM attempts',db)
meta=dict(db.execute('SELECT * FROM meta'))
db.close()
assert len(c)==8010 and len(o)==250200 and len(b)==12510
assert (o.status=='OK').all() and (o.ns>0).all() and (b.status=='OK').all()
keys=['kind','trial_session','case_id','method']
assert (o.groupby(keys).size()==4).all()
assert (o.groupby(keys)['rank'].nunique()==1).all()
assert not o.duplicated(keys+['repetition']).any()
assert not c.id.duplicated().any()
t=o.groupby(keys).agg(rank=('rank','first'),median_ns=('ns','median'),total_ns=('ns','sum')).reset_index()
t=t.merge(c.drop(columns='kind'),left_on='case_id',right_on='id',validate='many_to_one')
refs=pd.DataFrame([json.loads(s) for s in t.reference_json]);t=pd.concat([t,refs],axis=1)
t['hit']=t['rank']==t.ideal
t['evaluable']=t.reference_status=='SEPARADA'
t['numeric_hit']=t.evaluable & (t['rank']==t.numeric_rank)
control=t[t.method=='M1'][keys[:-1]+['rank','hit','numeric_hit','median_ns']].rename(columns={v:'numpy_'+v for v in ['rank','hit','numeric_hit','median_ns']})
t=t.merge(control,on=keys[:-1],validate='many_to_one')
t['gains']=t.hit & ~t.numpy_hit;t['losses']=~t.hit & t.numpy_hit
t['gains_numeric']=t.evaluable & t.numeric_hit & ~t.numpy_numeric_hit
t['losses_numeric']=t.evaluable & ~t.numeric_hit & t.numpy_numeric_hit
t['concordance']=t['rank']==t.numpy_rank
t['full_false']=t.evaluable & (t['rank']==t[['m','n']].min(axis=1)) & (t.numeric_rank<t[['m','n']].min(axis=1))
t.to_csv(OUT/'por_matriz.csv',index=False)
cfg=['kind','trial_session','layout','scale','m','n','family','fraction','method']
config=t.groupby(cfg).agg(N=('hit','size'),hits=('hit','sum'),eval=('evaluable','sum'),nhits=('numeric_hit','sum'),
    median_ns=('median_ns','median'),numpy_ns=('numpy_median_ns','median'),total_ns=('total_ns','sum')).reset_index()
config['S']=config.numpy_ns/config.median_ns
config.to_csv(OUT/'configuraciones.csv',index=False)
summaries=[]
for ix,g in t.groupby(cfg[:4]+['method']):
    sub=config
    for k,v in zip(cfg[:4]+['method'],ix):sub=sub[sub[k]==v]
    G=np.exp(sub.assign(l=np.log(sub.S)).groupby(['m','n','family']).l.mean().groupby(['m','n']).mean().mean())
    Hw=sub.assign(h=sub.hits/sub.N).groupby(['m','n','family']).h.mean().groupby(['m','n']).mean().mean()
    summaries.append(dict(zip(cfg[:4]+['method'],ix),N=len(g),hits=int(g.hit.sum()),H=g.hit.mean(),Hw=Hw,G=G,T=g.total_ns.sum()/1e9,
        evaluable=int(g.evaluable.sum()),nhits=int(g.numeric_hit.sum()),gains=int(g.gains.sum()),losses=int(g.losses.sum()),
        ngains=int(g.gains_numeric.sum()),nlosses=int(g.losses_numeric.sum()),concordance=int(g.concordance.sum()),full_false=int(g.full_false.sum())))
s=pd.DataFrame(summaries);s.to_csv(OUT/'resumen.csv',index=False)
f=t[t.kind=='fiabilidad']
profile=f.groupby(['layout','family','scale','method']).agg(N=('hit','size'),hits=('hit','sum'),evaluable=('evaluable','sum'),
    nhits=('numeric_hit','sum'),nlosses=('losses_numeric','sum'),full_false=('full_false','sum')).reset_index()
profile.to_csv(OUT/'perfiles.csv',index=False)
scaled=[]
for ix,g in f.groupby(['layout','family','method']):
    ranks=g.pivot(index='base_id',columns='scale',values='rank')
    evals=g.pivot(index='base_id',columns='scale',values='evaluable')
    num=g.pivot(index='base_id',columns='scale',values='numeric_rank')
    clear=evals.all(axis=1)
    stable_ref=num.nunique(axis=1)==1
    change=ranks.nunique(axis=1)>1
    scaled.append(dict(zip(['layout','family','method'],ix),bases=len(ranks),changed=int(change.sum()),
        clear_all=int(clear.sum()),clear_changed=int((clear & change).sum()),
        stable_ref_all=int((clear & stable_ref).sum()),stable_ref_changed=int((clear & stable_ref & change).sum())))
pd.DataFrame(scaled).to_csv(OUT/'escalado.csv',index=False)
refcases=c[c.kind=='fiabilidad'].reset_index(drop=True)
refcases=pd.concat([refcases,pd.DataFrame([json.loads(v) for v in refcases.reference_json])],axis=1)
refcases.groupby(['layout','family','scale','reference_status']).size().rename('N').to_csv(OUT/'referencias.csv')
tem=t[t.kind=='temporal']
assert (tem.groupby(['case_id','method'])['rank'].nunique()==1).all()
assert (tem.groupby('case_id').trial_session.nunique()==3).all()
environment=[json.loads(v) for v in a.environment if v]
report=dict(cases=len(c),calls=len(o),blocks=len(b),statuses=o.status.value_counts().to_dict(),stable_repetitions=True,
    stable_temporal_ranks=True,environment=[{k:v.get(k) for k in ['python','numpy','scipy','numpy_config','scipy_config','comparison_original','host','processor']} for v in environment],
    attempts=a.drop(columns='environment').to_dict('records'),reference_counts=refcases.reference_status.value_counts().to_dict(),
    driver_disagreements=int((refcases.gesdd_rank!=refcases.gesvd_rank).sum()))
print('TEMPORAL\n'+s[s.kind=='temporal'].round(5).to_string(index=False),flush=True)
print('FIABILIDAD\n'+s[s.kind=='fiabilidad'].round(5).to_string(index=False),flush=True)
print('ESCALADO\n'+pd.DataFrame(scaled).groupby(['layout','method']).sum(numeric_only=True).to_string(),flush=True)
print('ENTORNO',[(e['python'].split()[0],e['numpy'],e['scipy']) for e in environment],flush=True)


wb=load_workbook(SOURCE/'resultados_confirmacion.xlsx',read_only=True,data_only=True)
table_counts={}
for name in wb.sheetnames:
    if name=='Graficas':continue
    rows=wb[name].iter_rows(values_only=True);headers=next(rows);records=list(rows);table_counts[name]=len(records)
    if name=='Mediciones':
        x=pd.DataFrame(records,columns=headers)

        x['error']=x.error.fillna('')
        pd.testing.assert_frame_equal(x.sort_values(keys+['repetition']).reset_index(drop=True),o.sort_values(keys+['repetition']).reset_index(drop=True),check_dtype=False)
    if name=='Matrices':
        pd.testing.assert_frame_equal(pd.DataFrame(records,columns=headers).sort_values('id').reset_index(drop=True),c.sort_values('id').reset_index(drop=True),check_dtype=False)
    if name=='Cobertura':assert all(row[-1]==0 and row[-2]==0 for row in records)
    if name=='Resumen':
        x=pd.DataFrame(records,columns=headers)
        merged=s.merge(x,on=cfg[:4]+['method'],validate='one_to_one')
        assert len(merged)==len(s)==len(x)
        for left,right in [('N','matrices'),('hits','ideal_hits'),('G_x','G_y'),('T','T_s'),('nhits','numeric_hits'),('evaluable','numeric_evaluable'),('losses','losses_ideal')]:
            assert np.allclose(merged[left],merged[right],rtol=1e-12,atol=1e-12),(left,right)
wb.close()
report['excel_sheets']=table_counts
report['excel_all_measurements_match']=True
report['excel_summary_matches']=True
report['input_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [SOURCE/'resultados_confirmacion.sqlite',SOURCE/'resultados_confirmacion.xlsx']}
(OUT/'auditoria.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('Auditoría completa:',table_counts,flush=True)
