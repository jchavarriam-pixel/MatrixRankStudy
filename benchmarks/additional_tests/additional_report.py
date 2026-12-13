"""Export additional experiments to Excel, keeping sessions, spectral layouts and scales separate."""
import json
from pathlib import Path
import sqlite3
import uuid

from experiment_design import METHODS, sizes


def export_results(directory):
    """Generate the workbook from completed additional study records."""
    import numpy as np
    import pandas as pd
    from openpyxl import Workbook
    from openpyxl.chart import BarChart, Reference
    from campaign_workbook import Sheets

    directory=Path(directory)
    db=sqlite3.connect((directory/'additional_results.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    try:
        db.execute('BEGIN')
        meta=dict(db.execute('SELECT key,value FROM meta'))
        plan=json.loads(meta['specification'])['plan']
        cases=pd.read_sql_query('SELECT * FROM cases',db)
        obs=pd.read_sql_query('SELECT * FROM observations',db)
        blocks=pd.read_sql_query('SELECT * FROM blocks',db)
        attempts=pd.read_sql_query('SELECT * FROM attempts',db)
        events=pd.read_sql_query('SELECT * FROM events',db)
    finally:
        db.close()
    book=Workbook(write_only=True)
    writers=[]

    def sheet(name,frame):
        """Build a report sheet from the supplied records."""
        writer=Sheets(book,name,list(frame.columns));writers.append(writer)
        for row in frame.itertuples(index=False,name=None):
            writer.add([None if v is pd.NA or (not isinstance(v,(str,list,dict)) and pd.isna(v)) else v for v in row])
        writer.finish()
        return writer.sheet

    guide=[
        ('Alcance','Confirmación adicional; los tiempos no sustituyen ni se fusionan con la campaña histórica.'),
        ('Temporal','Tres sesiones sobre exactamente las mismas matrices; semillas nuevas frente a la campaña anterior.'),
        ('Sesiones','Se informan separadas. Repetir una matriz en otra sesión no crea otra matriz independiente.'),
        ('Rango ideal','Entero de la construcción, antes del redondeo; no certifica el rango algebraico de la matriz float64 almacenada.'),
        ('Rango numérico','Referencia diagnóstica q*eps*sigma_max, con SVD GESDD y GESVD fuera del cronómetro.'),
        ('SEPARADA','Drivers coincidentes y distancias relativas al umbral >0.25 para espectros calculados y prescrito. Criterio descriptivo, no certificación.'),
        ('FRONTERIZA','Drivers discrepantes o proximidad al umbral; no se cuentan como aciertos/errores numéricos concluyentes.'),
        ('Escalado','Se usa la misma matriz base multiplicada por cada escala; se guardan su identificador y hash.'),
        ('Comparación','Soporte común: todos los métodos de una matriz/sesión completados y con rangos estables.'),
        ('G','Cociente de medianas por configuración; promedio geométrico equilibrando fracciones, familias/perfiles y formas. Mayor que 1: más rápido que NumPy.'),
        ('T','Suma de tiempos de las llamadas en el soporte común; menor es mejor. Tiene pesos distintos de G.'),
        ('Fiabilidad','G se presenta por construcción y escala, nunca mezclando escalas como muestras independientes.'),
        ('Intervalos','Este informe conserva los datos para análisis emparejado posterior; no calcula intervalos suponiendo sesiones independientes por matriz.'),
        ('Errores','Mediciones y Cobertura conservan fallos. El soporte común excluye todo el bloque de las comparaciones, no sólo el método fallido.'),
        ('Pausa','Un bloque parcial se descarta. Se regenera la entrada, verifica su hash y repite el bloque con calentamiento.'),
        ('Configuración',json.dumps(plan,ensure_ascii=False)),
        ('Código SHA256',json.loads(meta['specification'])['sources']),
    ]
    sheet('Lectura',pd.DataFrame(guide,columns=['Concepto','Explicacion']))
    planned=sizes(plan);coverage=[]
    for kind in ('temporal','fiabilidad'):
        for session in range(1,plan[kind]['sessions']+1):
            part=blocks[(blocks.kind==kind)&(blocks.trial_session==session)]
            coverage.append([kind,session,planned[kind]['matrices'],len(part),int((part.status!='OK').sum()),planned[kind]['matrices']-len(part)])
    sheet('Cobertura',pd.DataFrame(coverage,columns=['prueba','sesion','bloques_previstos','bloques_guardados','bloques_con_error','pendientes']))
    frames=[]
    if not obs.empty:
        key=['kind','trial_session','case_id','method']
        for index,group in obs.groupby(key,sort=False):
            ranks=group['rank'].dropna().unique()
            valid=len(group)==plan['repetitions'] and (group.status=='OK').all() and len(ranks)==1
            times=np.sort(group.loc[group.status=='OK','ns'].dropna().to_numpy(dtype=np.int64))
            median2=int(times[(len(times)-1)//2]+times[len(times)//2]) if len(times) else None
            frames.append(dict(zip(key,index),valid=bool(valid),rank=int(ranks[0]) if valid else None,
                repetitions=len(group),errors=int((group.status!='OK').sum()),median_twice_ns=median2,
                median_ms=median2/2e6 if median2 is not None else None,
                total_s=float(times.sum()/1e9) if len(times) else None,
                within_sd_ms=float(np.std(times/1e6,ddof=1)) if len(times)>1 else None))
    bymatrix=pd.DataFrame(frames)
    if not bymatrix.empty:
        bymatrix=bymatrix.merge(cases.drop(columns='kind'),left_on='case_id',right_on='id',validate='many_to_one')
        refs=pd.DataFrame([json.loads(v) for v in bymatrix.reference_json])
        bymatrix=pd.concat([bymatrix.reset_index(drop=True),refs],axis=1)
        for column in ('numeric_rank','reference_status'):
            if column not in bymatrix:bymatrix[column]=None
        bymatrix['ideal_hit']=bymatrix.valid & (bymatrix['rank']==bymatrix.ideal)
        bymatrix['numeric_evaluable']=bymatrix.valid & (bymatrix.reference_status=='SEPARADA')
        bymatrix['numeric_hit']=bymatrix.numeric_evaluable & (bymatrix['rank']==bymatrix.numeric_rank)
        common=bymatrix.groupby(['kind','trial_session','case_id']).valid.agg(['all','size']).reset_index()
        common['common']=common['all'] & (common['size']==common.kind.map(lambda k:len(plan[k]['methods'])))
        bymatrix=bymatrix.merge(common[['kind','trial_session','case_id','common']],on=['kind','trial_session','case_id'])
        control=bymatrix[bymatrix.method=='M1'][['kind','trial_session','case_id','rank','ideal_hit','numeric_hit','median_ms']].rename(
            columns={'rank':'numpy_rank','ideal_hit':'numpy_ideal_hit','numeric_hit':'numpy_numeric_hit','median_ms':'numpy_ms'})
        bymatrix=bymatrix.merge(control,on=['kind','trial_session','case_id'],how='left',validate='many_to_one')
        bymatrix['gain_ideal']=bymatrix.common & bymatrix.ideal_hit & ~bymatrix.numpy_ideal_hit.fillna(False).astype(bool)
        bymatrix['loss_ideal']=bymatrix.common & ~bymatrix.ideal_hit & bymatrix.numpy_ideal_hit.fillna(False).astype(bool)
        bymatrix['gain_numeric']=bymatrix.common & bymatrix.numeric_evaluable & bymatrix.numeric_hit & ~bymatrix.numpy_numeric_hit.fillna(False).astype(bool)
        bymatrix['loss_numeric']=bymatrix.common & bymatrix.numeric_evaluable & ~bymatrix.numeric_hit & bymatrix.numpy_numeric_hit.fillna(False).astype(bool)
        bymatrix['concordance_numpy']=bymatrix.common & (bymatrix['rank']==bymatrix.numpy_rank)
        bymatrix['full_but_numeric_deficient']=bymatrix.numeric_evaluable & (bymatrix['rank']==bymatrix[['m','n']].min(axis=1)) & (bymatrix.numeric_rank<bymatrix[['m','n']].min(axis=1))

    config_cols=['kind','trial_session','layout','scale','m','n','family','fraction','method']
    config=[];summary=[];contrasts=[]
    if not bymatrix.empty and bymatrix.common.any():
        common=bymatrix[bymatrix.common]
        for index,g in common.groupby(config_cols):
            denominator=float(np.median(g.numpy_ms))
            config.append(dict(zip(config_cols,index),matrices=len(g),ideal_hits=int(g.ideal_hit.sum()),
                numeric_evaluable=int(g.numeric_evaluable.sum()),numeric_hits=int(g.numeric_hit.sum()),
                gains_ideal=int(g.gain_ideal.sum()),losses_ideal=int(g.loss_ideal.sum()),
                gains_numeric=int(g.gain_numeric.sum()),losses_numeric=int(g.loss_numeric.sum()),
                concordances=int(g.concordance_numpy.sum()),mean_ms=float(g.median_ms.mean()),
                median_ms=float(g.median_ms.median()),sd_ms=float(g.median_ms.std()),
                total_s=float(g.total_s.sum()),S=denominator/float(g.median_ms.median())))
        configurations=pd.DataFrame(config)
        for index,g in common.groupby(['kind','trial_session','layout','scale','method']):
            part=configurations
            for col,value in zip(['kind','trial_session','layout','scale','method'],index):part=part[part[col]==value]
            logmean=part.assign(logS=np.log(part.S)).groupby(['m','n','family']).logS.mean().groupby(['m','n']).mean().mean()

            hw=(part.assign(H=part.ideal_hits/part.matrices).groupby(['m','n','family']).H.mean().groupby(['m','n']).mean().mean())
            frequencies=g.median_twice_ns.value_counts();modes=frequencies[frequencies==frequencies.max()]
            summary.append(dict(zip(['kind','trial_session','layout','scale','method'],index),
                matrices=len(g),ideal_hits=int(g.ideal_hit.sum()),H=float(g.ideal_hit.mean()),Hw=float(hw),
                numeric_evaluable=int(g.numeric_evaluable.sum()),numeric_hits=int(g.numeric_hit.sum()),
                H_numeric=float(g.numeric_hit.sum()/g.numeric_evaluable.sum()) if g.numeric_evaluable.sum() else None,
                G=float(np.exp(logmean)),T_s=float(g.total_s.sum()),mean_ms=float(g.median_ms.mean()),
                median_ms=float(g.median_ms.median()),sd_ms=float(g.median_ms.std()),
                mode_ms=float(modes.index[0]/2e6) if len(modes)==1 and modes.iloc[0]>1 else None,
                mode_frequency=int(modes.iloc[0]),gains_ideal=int(g.gain_ideal.sum()),losses_ideal=int(g.loss_ideal.sum()),
                gains_numeric=int(g.gain_numeric.sum()),losses_numeric=int(g.loss_numeric.sum()),
                concordances=int(g.concordance_numpy.sum()),
                full_but_numeric_deficient=int(g.full_but_numeric_deficient.sum())))
        summaries=pd.DataFrame(summary)
        for index,g in summaries.groupby(['kind','trial_session','layout','scale']):
            lookup=g.set_index('method')
            for base,variant in [('M10','M21'),('M11','M21'),('M10','M17'),('M14','M21')]:
                if base in lookup.index and variant in lookup.index:
                    a,b=lookup.loc[base],lookup.loc[variant]
                    contrasts.append(dict(zip(['kind','trial_session','layout','scale'],index),base=base,variant=variant,
                        G_variant_over_base=b.G/a.G,T_variant_over_base=b.T_s/a.T_s,
                        delta_ideal_hits=int(b.ideal_hits-a.ideal_hits),delta_numeric_hits=int(b.numeric_hits-a.numeric_hits)))
        summary_sheet=sheet('Resumen',summaries)
        sheet('Contrastes',pd.DataFrame(contrasts))
        sheet('Por configuracion',configurations)
        sheet('Por matriz',bymatrix.drop(columns=['reference_json','id']))
        scale_rows=[]
        spectral=bymatrix[bymatrix.kind=='fiabilidad']
        for (session,base,method),g in spectral.groupby(['trial_session','base_id','method']):
            normal=g[g.scale==1.]
            if normal.empty:continue
            original=normal.iloc[0]
            for _,row in g.iterrows():
                comparable=bool(original.common and row.common)
                scale_rows.append(dict(session=session,base_id=base,method=method,family=row.family,
                    m=int(row.m),n=int(row.n),fraction=row.fraction,layout=row.layout,sample=int(row['sample']),
                    scale=row.scale,ideal=int(row.ideal),rank_at_1=original['rank'],rank_scaled=row['rank'],
                    comparable=comparable,rank_changed=bool(row['rank']!=original['rank']) if comparable else None,
                    numeric_rank_at_1=original.numeric_rank,numeric_rank_scaled=row.numeric_rank,
                    reference_status=row.reference_status,
                    full_but_numeric_deficient=bool(row.full_but_numeric_deficient)))
        if scale_rows:sheet('Escalado',pd.DataFrame(scale_rows))

        charts=book.create_sheet('Graficas');charts.sheet_view.showGridLines=False
        labels=[]
        for rownum,row in enumerate(summaries.itertuples(index=False),2):
            if row.kind=='temporal':labels.append((rownum,row.trial_session))
        for i,session in enumerate(sorted({s for _,s in labels})):
            rows=[r for r,s in labels if s==session]
            for j,(field,title) in enumerate([('G','Aceleración ponderada: mayor es mejor'),('H','Recuperación ideal: mayor es mejor')]):
                chart=BarChart();chart.title=f'Sesión {session}: {title}'
                chart.add_data(Reference(summary_sheet,min_col=list(summaries.columns).index(field)+1,min_row=min(rows),max_row=max(rows)))
                chart.set_categories(Reference(summary_sheet,min_col=list(summaries.columns).index('method')+1,min_row=min(rows),max_row=max(rows)))
                chart.y_axis.title='G frente a NumPy' if field=='G' else 'Proporción de matrices'
                chart.legend=None;chart.width=17;chart.height=9
                charts.add_chart(chart,f'{"A" if j==0 else "K"}{1+i*19}')
    elif not bymatrix.empty:
        sheet('Por matriz',bymatrix.drop(columns=['reference_json','id']))
    sheet('Matrices',cases)
    sheet('Mediciones',obs)
    sheet('Sesiones y entorno',attempts)
    sheet('Eventos',events)
    sheet('Metodos',pd.DataFrame(METHODS.items(),columns=['ID_articulo','Nombre_programa']))
    output=directory/'additional_results.xlsx'
    temporary=directory/f'.report_{uuid.uuid4().hex}.xlsx'
    try:
        book.save(temporary)
        temporary.replace(output)
    finally:
        if temporary.exists():temporary.unlink()
    return output
