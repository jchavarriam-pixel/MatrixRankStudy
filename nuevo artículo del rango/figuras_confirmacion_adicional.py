"""Bootstrap matched sessions and render timing, spectral agreement and scale-sensitivity plots."""
from pathlib import Path
import json
from ejecutar_analisis_estable import configure
configure()
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nomenclatura_articulo import COLORS, INVERSE

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'analisis_confirmacion_adicional';OUT=ROOT/'figuras_revision'
OUT.mkdir(exist_ok=True)
t=pd.read_csv(DATA/'por_matriz.csv',low_memory=False);s=pd.read_csv(DATA/'resumen.csv');cfg=pd.read_csv(DATA/'configuraciones.csv')
tem=t[t.kind=='temporal'];rel=t[t.kind=='fiabilidad']
methods=['M1','M10','M11','M17','M21'];color={m:COLORS[INVERSE[m]] for m in ['M1','M10','M11','M14','M17','M21']}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(fig,name):
    """Save the figure in the image formats used by the study."""
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');fig.savefig(OUT/(name+'.png'),dpi=190,bbox_inches='tight');plt.close(fig)


rng=np.random.default_rng(20260924);B=2000
GB=np.zeros((B,3,5));TB=np.zeros_like(GB)
for ix,g in tem.groupby(['m','n','family','fraction'],sort=True):
    times=g.pivot(index='case_id',columns=['trial_session','method'],values='median_ns')
    totals=g.pivot(index='case_id',columns=['trial_session','method'],values='total_ns')
    cols=pd.MultiIndex.from_product([[1,2,3],methods])
    times=times.reindex(columns=cols).to_numpy().reshape(30,3,5)
    totals=totals.reindex(columns=cols).to_numpy().reshape(30,3,5)
    draws=rng.integers(0,30,size=(B,30))
    med=np.median(times[draws],axis=1)
    weight=1/(5*6*(4 if ix[2] in ['gaussian','latms_rank_deficient','column_permuted'] else 1))
    GB+=weight*np.log(med[:,:,0,None]/med)
    TB+=totals[draws].sum(axis=1)/1e9
GB=np.exp(GB)
np.savez_compressed(DATA/'bootstrap_temporal.npz',G=GB,T=TB,seed=20260924)
contrasts=[]
for session in [1,2,3]:
    direct=s[(s.kind=='temporal')&(s.trial_session==session)].set_index('method')
    for base,variant in [('M10','M21'),('M11','M21'),('M10','M17'),('M21','M17')]:
        i,j=methods.index(base),methods.index(variant)
        result=dict(session=session,base=base,variant=variant)
        for name,values in [('G',GB),('T',TB)]:
            ratio=values[:,session-1,j]/values[:,session-1,i]
            result[name]=float(direct.loc[variant,name]/direct.loc[base,name])
            result[name+'_low'],result[name+'_high']=map(float,np.quantile(ratio,[.025,.975]))
        contrasts.append(result)
pd.DataFrame(contrasts).to_csv(DATA/'contrastes_temporales.csv',index=False)
print(pd.DataFrame(contrasts).round(5).to_string(index=False),flush=True)
fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
for mid in methods:
    g=s[(s.kind=='temporal')&(s.method==mid)].sort_values('trial_session')
    control=s[(s.kind=='temporal')&(s.method=='M1')].sort_values('trial_session')
    axes[0].plot([1,2,3],g.G,'o-',label=mid,color=color[mid])
    axes[1].plot([1,2,3],g['T'].to_numpy()/control['T'].to_numpy(),'o-',label=mid,color=color[mid])
for ax in axes:
    ax.set_xticks([1,2,3]);ax.set_xlabel('Sesión temporal');ax.grid(alpha=.2);ax.axhline(1,color='gray',ls=':')
axes[0].set_ylabel('Aceleración ponderada G (mayor es mejor)');axes[0].set_ylim(.9,2.8)
axes[1].set_ylabel('Tiempo total / tiempo NumPy (menor es mejor)');axes[1].set_ylim(.48,1.08)
axes[0].legend(ncol=5,loc='lower left',bbox_to_anchor=(0,1.02),fontsize=9)
save(fig,'adicional_sesiones')

fam_order=['gaussian','latms_rank_deficient','column_permuted','latms_geometric','random_gaussian_full','grcar']
fam_labels=['Gaussiana prescrita','Espectro deficiente','Columnas permutadas','Espectro geométrico','Normal completa','Grcar']
family=cfg[cfg.kind=='temporal'].assign(logS=lambda d:np.log2(d.S)).groupby(['family','method']).logS.mean().unstack('method').reindex(fam_order)
family.to_csv(DATA/'familias_velocidad.csv')
fig,ax=plt.subplots(figsize=(8.2,4.4),layout='constrained')
values=family[['M10','M11','M17','M21']].to_numpy()
im=ax.imshow(values,cmap='RdBu',vmin=-3,vmax=3,aspect='auto')
ax.set_xticks(range(4),['M10','M11','M17','M21']);ax.set_yticks(range(6),fam_labels)
for i in range(6):
    for j in range(4):ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',color='white' if abs(values[i,j])>1.15 else 'black')
fig.colorbar(im,ax=ax,label=r'$\log_2$ de la aceleración (positivo: más rápido que NumPy)')
save(fig,'adicional_familias')

prof=['separado','gram_debil','gram_fuerte','umbral_debajo','umbral_cerca','umbral_encima']
prof_labels=['Separado','Gram\ndébil','Gram\nfuerte','Bajo\numbral','En el\numbral','Sobre\numbral']
rm=['M1','M10','M14','M17','M21']
fig,axes=plt.subplots(2,2,figsize=(10.5,7.6),layout='constrained')
for col,(layout,title) in enumerate([('diagonal_permutada','Diagonal permutada'),('densa_ortogonal','Densa ortogonal')]):
    frame=rel[(rel.layout==layout)&(rel.scale==1.)]
    for row,(metric,titlemetric) in enumerate([('hit','Recuperación ideal'),('numeric_hit','Concordancia numérica evaluable')]):
        view=frame if row==0 else frame[frame.evaluable]
        values=100*view.groupby(['method','family'])[metric].mean().unstack('family').reindex(index=rm,columns=prof).to_numpy()
        cmap=plt.get_cmap('Blues').copy();cmap.set_bad('#dddddd')
        im=axes[row,col].imshow(values,vmin=0,vmax=100,cmap=cmap,aspect='auto')
        axes[row,col].set_title(f'{title}: {titlemetric}',fontsize=10)
        axes[row,col].set_xticks(range(6),prof_labels,fontsize=8);axes[row,col].set_yticks(range(5),rm)
        for i in range(5):
            for j in range(6):
                value=values[i,j];text='NE' if not np.isfinite(value) else f'{value:.1f}'
                axes[row,col].text(j,i,text,ha='center',va='center',fontsize=8,color='white' if value>65 else 'black')
fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.025,label='Porcentaje (%)')
save(fig,'adicional_espectro')

scaled=pd.read_csv(DATA/'escalado.csv')
agg=scaled[scaled.layout=='densa_ortogonal'].groupby('method').sum(numeric_only=True).reindex(rm)
fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
for ax,field,denom,title in zip(axes,['changed','stable_ref_changed'],[960,800],['Todas las bases densas (960)','Bases densas evaluables (800)']):
    ax.bar(rm,agg[field],color=[color[m] for m in rm]);ax.set_title(title)
    ax.set_ylabel('Matrices cuyo rango cambia entre escalas');ax.set_ylim(0,165);ax.grid(axis='y',alpha=.2)
    for i,v in enumerate(agg[field]):ax.text(i,v+3,str(int(v)),ha='center')
save(fig,'adicional_escalado')


details={}
for kind,g in [('temporal',tem[tem.trial_session==1]),('fiabilidad',rel)]:
    p=g.pivot(index='case_id',columns='method',values='rank')
    details[kind+'_M10_M21_equal']=bool((p.M10==p.M21).all())
    details[kind+'_M17_M10_different']=int((p.M17!=p.M10).sum())
details['temporal_failures']=tem[~tem.hit].groupby(['trial_session','method','family']).size().rename('count').reset_index().to_dict('records')
bad=rel[(rel.scale==1.)&rel.evaluable&~rel.numeric_hit]
details['numeric_failures']=bad.groupby(['layout','method','family']).size().rename('count').reset_index().to_dict('records')
details['dense_underthreshold_by_shape']=rel[(rel.scale==1.)&(rel.layout=='densa_ortogonal')&(rel.family=='umbral_debajo')].groupby(['m','n','method']).agg(N=('hit','size'),numeric_hits=('numeric_hit','sum'),ideal_hits=('hit','sum')).reset_index().to_dict('records')
details['gram_full_cases']=int((rel[(rel.scale==1.)&(rel.method=='M14')]['rank']==rel[(rel.scale==1.)&(rel.method=='M14')][['m','n']].min(axis=1)).sum())
(DATA/'interpretacion.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
print('Cuatro figuras generadas.',flush=True)
