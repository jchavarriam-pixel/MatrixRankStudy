"""Label every candidate and recompute dominance from the current data."""
import sys; from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(ROOT))
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from nomenclatura_articulo import COLORS as colors, finish_labels
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':180})
s=pd.read_csv(ROOT/'analisis_25_metodos/resumen_etapas.csv');q=s.query("stage=='Confirmacion' and valid>0").set_index('method')
fig,ax=plt.subplots(figsize=(9,6),layout='constrained')
props=q.drop(index=['M01','M14','M15']);pareto=[]
for k,r in props.iterrows():
    dom=((props.G>=r.G)&(props.weighted_hit>=r.weighted_hit)&((props.G>r.G)|(props.weighted_hit>r.weighted_hit))).any()
    if not dom:pareto.append(k)
ax.scatter(props.G,100*props.weighted_hit,c='#9dabb1',s=35)
front=props.loc[pareto].sort_values('G');ax.plot(front.G,100*front.weighted_hit,'o-',c='#197c89',label='Candidatos no dominados')
hi=pareto+['M08','M09','M10','M15','M01','M14']
for k in hi:
    r=q.loc[k];ax.scatter(r.G,100*r.weighted_hit,color=colors.get(k,'#197c89'),s=50)
# offsets in data IDs (data -> article: M01=M3,M02..M13=M4..M15,M14=M2,M15=M1)
off={'M08':(0,-15),'M16':(-30,-4),'M09':(6,-4),'M04':(5,6),'M05':(5,5),'M06':(-6,8),'M07':(-3,10),
     'M03':(5,-12),'M13':(-28,-12),'M18':(5,-3),'M24':(-30,-4),'M11':(5,-4),'M19':(-2,8),'M20':(5,7),'M17':(5,7),'M21':(5,7),
     'M22':(5,-4),'M23':(5,-4),'M25':(5,-4),'M01':(5,-12),'M14':(5,5),'M10':(5,5),'M12':(5,5),'M15':(5,5)}
for k,r in q.iterrows():
    gray=k not in hi
    o=off.get(k,(5,5))
    ax.annotate(k,(r.G,100*r.weighted_hit),xytext=o,textcoords='offset points',fontsize=8 if gray else 9,color='#5f6b70' if gray else 'black')
ax.axvline(1,c='gray',ls='--');ax.axhline(100*q.loc['M15','weighted_hit'],c='gray',ls=':')
ax.set_xscale('log');ax.set_xticks([.25,.5,1,2,3,5],['0,25','0,5','1','2','3','5'])
ax.set_xlabel('Aceleración G (mayor = más rápido)');ax.set_ylabel('Recuperación ideal ponderada (%)');ax.legend(loc='lower left');ax.grid(alpha=.2)
finish_labels(fig)
for e in ('pdf','png'): fig.savefig(ROOT/'figuras_revision'/('frontera_tiempo_aciertos_etiquetas.'+e),bbox_inches='tight')
