"""Render the main confirmation plots from audited summaries. Convert stored method IDs only when labeling the plots."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from nomenclatura_articulo import ORDER, COLORS, NAMES, MARKERS, STYLES, finish_labels

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'analisis_25_metodos'; OUT=ROOT/'figuras_revision';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'savefig.dpi':180,'axes.titlesize':11,'axes.labelsize':10})
s=pd.read_csv(DATA/'resumen_etapas.csv');cf=pd.read_csv(DATA/'configuraciones.csv')
f=pd.read_csv(DATA/'familias.csv');d=pd.read_csv(DATA/'dimensiones.csv')
q=s.query("stage=='Confirmacion' and valid>0").set_index('method')
ids=ORDER; cc=cf.query("stage=='Confirmacion' and valid>0")
selected=['M01','M08','M09','M12','M15','M17','M20','M21','M14']
colors=COLORS
short={'M14':'LUP externo (Python)','M01':'RankLU acelerada','M08':'QR GEQP3','M09':'QR truncada','M12':'Gram','M15':'NumPy','M17':'Multistart + QR','M20':'LU adapt. completa','M21':'Gram + QR'}
families=['gaussian','random_gaussian_full','random_uniform_full','random_rademacher_full','random_sparse_full','latms_geometric','latms_rank_deficient','column_permuted','hilbert','lotkin','kahan','grcar','pascal','vandermonde']
flabel=['Gauss. prescrita','Normal completa','Uniforme','Signos estruct.','Dispersa estruct.','Espectro geom.','Espectro defic.','Columnas perm.','Hilbert','Lotkin','Kahan','Grcar','Pascal','Vandermonde']

def save(fig,name):
    """Save the figure in the image formats used by the study."""
    finish_labels(fig)
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(OUT/(name+'.png'),bbox_inches='tight')
    plt.close(fig)
    print('Figura:',name,flush=True)


order=q.sort_values('G',ascending=False).index
fig,ax=plt.subplots(1,2,figsize=(9.4,9),sharey=True,layout='constrained')
y=np.arange(len(order)); v=q.loc[order]
barcolors=['#444444' if k in ['M01','M14','M15'] else '#277e9a' for k in order]
ax[0].barh(y,v.G,color=barcolors,height=.7)
ax[0].errorbar(v.G,y,xerr=[v.G-v.G_low,v.G_high-v.G],fmt='none',ecolor='black',capsize=2,lw=.8)
ax[0].axvline(1,color='black',ls='--',lw=1);ax[0].set_xlabel('Aceleración G frente a NumPy (mayor = más rápido)')
ax[1].barh(y,100*v.weighted_hit,color=barcolors,height=.7)
ax[1].errorbar(100*v.weighted_hit,y,xerr=[100*(v.weighted_hit-v.H_low),100*(v.H_high-v.weighted_hit)],fmt='none',ecolor='black',capsize=2,lw=.8)
ax[1].axvline(100*q.loc['M15','weighted_hit'],color='black',ls='--',lw=1)
ax[1].set_xlabel('Recuperación ideal ponderada (%)');ax[1].set_xlim(0,81)
ax[0].set_yticks(y,[k+' '+NAMES[k] for k in order]);ax[0].invert_yaxis()
for axis in ax:axis.grid(axis='x',alpha=.2);axis.set_axisbelow(True)
ax[0].set_title('Confirmación: velocidad');ax[1].set_title('Confirmación: aciertos')
save(fig,'ranking_confirmacion')

def heatmap_pair(table,index,columns,labels,name,title):
    """Render recovery and relative speed on separate scales."""
    h=table.pivot(index='method',columns=index,values='hit').reindex(index=ids,columns=columns)*100
    t=np.log2(table.pivot(index='method',columns=index,values='G').reindex(index=ids,columns=columns))
    fig,ax=plt.subplots(1,2,figsize=(15,10),sharey=True,layout='constrained')
    im=ax[0].imshow(h,aspect='auto',vmin=0,vmax=100,cmap='YlGnBu')
    lim=max(abs(t.to_numpy().min()),abs(t.to_numpy().max()))
    im2=ax[1].imshow(t,aspect='auto',norm=TwoSlopeNorm(0,-lim,lim),cmap='RdBu')
    for a in ax:a.set_xticks(range(len(labels)),labels,rotation=60,ha='right');a.set_yticks(range(len(ids)),ids)
    for i in range(len(ids)):
        for j in range(len(labels)):
            ax[0].text(j,i,f'{h.iloc[i,j]:.0f}',ha='center',va='center',fontsize=7,color='white' if h.iloc[i,j]>65 else 'black')
            ax[1].text(j,i,f'{t.iloc[i,j]:.1f}',ha='center',va='center',fontsize=7,color='white' if abs(t.iloc[i,j])>lim*.65 else 'black')
    ax[0].set_title(title+': recuperación (%)');ax[1].set_title(title+': log₂ de aceleración')
    fig.colorbar(im,ax=ax[0],shrink=.6);fig.colorbar(im2,ax=ax[1],shrink=.6)
    save(fig,name)

    for matrix,kind,cmap,norm in [(h,'aciertos','YlGnBu',plt.Normalize(0,100)),(t,'tiempo','RdBu',TwoSlopeNorm(0,-lim,lim))]:
        fig,a=plt.subplots(figsize=(7.2,8.3),layout='constrained')
        im=a.imshow(matrix,aspect='auto',cmap=cmap,norm=norm)
        a.set_xticks(range(len(labels)),labels,rotation=60,ha='right',fontsize=8)
        a.set_yticks(range(len(ids)),ids,fontsize=9)
        for i in range(len(ids)):
            for j in range(len(labels)):
                value=matrix.iloc[i,j]
                value=0.0 if abs(value)<.05 else value
                dark=(value>65) if kind=='aciertos' else abs(value)>lim*.65
                a.text(j,i,f'{value:.0f}' if kind=='aciertos' else f'{value:.1f}',ha='center',va='center',fontsize=7,color='white' if dark else 'black')
        a.set_title(title+(': recuperación (%)' if kind=='aciertos' else ': log₂ de aceleración'))
        fig.colorbar(im,ax=a,shrink=.6)
        save(fig,name+'_'+kind)

heatmap_pair(f.query("stage=='Confirmacion'"),'family',families,flabel,'familias_confirmacion','Familias')
dd=d.query("stage=='Confirmacion'").copy();dd['shape']=dd.m.astype(str)+'×'+dd.n.astype(str)
shapes=[f'{m}×{n}' for m in [50,400,700] for n in [50,400,700]]
heatmap_pair(dd,'shape',shapes,shapes,'dimensiones_confirmacion','Dimensiones')

fig,ax=plt.subplots(3,2,figsize=(11,10),layout='constrained')
for i,fam in enumerate(['gaussian','latms_rank_deficient','column_permuted']):
    for method in ['M15','M01','M09','M12','M17','M20','M21','M14']:
        rows=cc.query('family==@fam and method==@method').groupby('fraction').agg(hit=('hit','mean'),speed=('speed',lambda x:np.exp(np.log(x).mean())))
        ax[i,0].plot(rows.index,100*rows.hit,marker=MARKERS[method],ls=STYLES[method],lw=1.5,color=colors[method],label=method+' '+short[method])
        ax[i,1].plot(rows.index,rows.speed,marker=MARKERS[method],ls=STYLES[method],lw=1.5,color=colors[method])
    ax[i,0].set_ylim(-4,104);ax[i,1].set_yscale('log');ax[i,1].set_yticks([.1,.2,.5,1,2,5],['0,1','0,2','0,5','1','2','5']);ax[i,1].set_ylim(.1,6);ax[i,1].axhline(1,c='gray',ls='--')
    ax[i,0].set_ylabel(flabel[families.index(fam)]+'\nAciertos (%)');ax[i,1].set_ylabel('Aceleración')
    for a in ax[i]:a.set_xticks([.1,.5,.9,1]);a.grid(alpha=.2);a.set_xlabel('Fracción de rango')
ax[0,0].legend(fontsize=8,ncol=2,loc='lower right')
save(fig,'fracciones_confirmacion')

fig,ax=plt.subplots(figsize=(10,8),layout='constrained');order=q.sort_values('hits').index;y=np.arange(len(order))
ax.barh(y,q.loc[order,'gains'],color='#238b70',label='Ganancias');ax.barh(y,-q.loc[order,'losses'],color='#d45a49',label='Pérdidas')
ax.set_yticks(y,order);ax.axvline(0,c='black',lw=.7);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
ax.set_xlabel('Número de matrices (derecha: gana aciertos; izquierda: pierde aciertos)');ax.legend()
save(fig,'ganancias_perdidas')

fig,ax=plt.subplots(1,2,figsize=(11,5),layout='constrained')
for method in selected:
    r=s[s.method==method].set_index('stage').loc[['Exploracion','Principal','Confirmacion']]
    ax[0].plot(range(3),r.G,marker=MARKERS[method],ls=STYLES[method],label=method,color=colors[method]);ax[1].plot(range(3),100*r.weighted_hit,marker=MARKERS[method],ls=STYLES[method],label=method,color=colors[method])
for a in ax:a.set_xticks(range(3),['Exploración','Principal','Confirmación']);a.grid(alpha=.2)
ax[0].set_ylabel('Aceleración G');ax[1].set_ylabel('Recuperación ponderada (%)');ax[0].legend(ncol=2,fontsize=9)
save(fig,'consistencia_etapas')

fig,ax=plt.subplots(figsize=(9,6),layout='constrained')
props=q.drop(index=['M01','M14','M15']);pareto=[]
for k,r in props.iterrows():
    dominated=((props.G>=r.G)&(props.weighted_hit>=r.weighted_hit)&((props.G>r.G)|(props.weighted_hit>r.weighted_hit))).any()
    if not dominated:pareto.append(k)
ax.scatter(props.G,100*props.weighted_hit,c='#9dabb1',s=35)
front=props.loc[pareto].sort_values('G');ax.plot(front.G,100*front.weighted_hit,'o-',c='#197c89',label='Candidatos no dominados')
for k in pareto+['M08','M09','M10','M15','M01','M14']:
    r=q.loc[k];ax.scatter(r.G,100*r.weighted_hit,color=colors.get(k,'#197c89'),s=50)
    offsets={'M08':(-28,-14),'M09':(3,-12),'M21':(5,7),'M17':(5,7),'M20':(5,7),'M07':(-3,10),'M03':(5,-12)}
    ax.annotate(k,(r.G,100*r.weighted_hit),xytext=offsets.get(k,(5,5)),textcoords='offset points',fontsize=9)
ax.axvline(1,c='gray',ls='--');ax.axhline(100*q.loc['M15','weighted_hit'],c='gray',ls=':')
ax.set_xscale('log');ax.set_xticks([.25,.5,1,2,3,5],['0,25','0,5','1','2','3','5']);ax.set_xlabel('Aceleración G (mayor = más rápido)');ax.set_ylabel('Recuperación ideal ponderada (%)');ax.legend(loc='lower left');ax.grid(alpha=.2)
save(fig,'frontera_tiempo_aciertos')

fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
for method in ['M08','M09','M10','M12','M17','M21','M14']:
    r=cc[cc.method==method]
    eligible_speeds=r.loc[(r.concordance==r.samples)&r.speed.between(1,20),'speed'].to_numpy()
    threshold=np.unique(np.r_[1.0,eligible_speeds,20.0])
    coverage=[100*np.mean((r.speed>=v)&(r.concordance==r.samples)) for v in threshold]
    ax.step(threshold,coverage,where='pre',label=method+' '+short.get(method,'GELSY'),color=colors[method],ls=STYLES[method],lw=1.8)
ax.set_xscale('log');ax.set_xticks([1,1.5,2,3,5,10,20],['1','1,5','2','3','5','10','20']);ax.set_xlabel('Aceleración mínima exigida');ax.set_ylabel('Configuraciones con igual rango que NumPy (%)');ax.set_ylim(0,100);ax.grid(alpha=.2);ax.legend(fontsize=9)
save(fig,'cobertura_numpy')

fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
ax.bar(np.arange(len(ids)),100*q.loc[ids,'within_cv_median'],color='#277e9a',label='Mediana')
ax.scatter(np.arange(len(ids)),100*q.loc[ids,'within_cv_p95'],color='#b85736',s=24,label='Percentil 95')
ax.set_xticks(np.arange(len(ids)),ids,rotation=60);ax.set_ylabel('CV de las cuatro mediciones por matriz (%)');ax.legend();ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
save(fig,'variabilidad_temporal')


fig,ax=plt.subplots(1,2,figsize=(11,5),layout='constrained')
for a,fam in zip(ax,['gaussian','latms_rank_deficient']):
    for method in ['M01','M08','M09','M12','M17','M20','M21','M15','M14']:
        r=cc.query('family==@fam and method==@method and fraction==0.5').copy()
        r['shape']=r.m.astype(str)+'×'+r.n.astype(str);r=r.set_index('shape').loc[shapes]
        a.plot(range(9),r.median_ms,marker=MARKERS[method],ls=STYLES[method],color=colors[method],label=method,lw=1.3,ms=3)
    a.set_yscale('log');a.set_xticks(range(9),shapes,rotation=60,ha='right');a.set_ylabel('Tiempo mediano (ms)');a.set_title(flabel[families.index(fam)]+'; fracción 0,5');a.grid(alpha=.2)
ax[0].legend(ncol=2,fontsize=8)
save(fig,'tiempos_absolutos')
print('Pareto:',pareto,flush=True)
