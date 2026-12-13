"""Plot scalability results by shape and rank fraction, keeping absolute times separate from relative speed."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from nomenclatura_articulo import ORDER, COLORS, MARKERS, STYLES, finish_labels

P=Path(__file__).resolve().parent;D=P/'analisis_25_metodos';O=P/'figuras_revision';O.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'savefig.dpi':180,
                     'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.6})
s=pd.read_csv(D/'resumen_etapas.csv');s=s[(s.stage=='Escalabilidad')&(s.valid>0)].set_index('method')
c=pd.read_csv(D/'configuraciones.csv');c=c[(c.stage=='Escalabilidad')&(c.valid>0)]
f=pd.read_csv(D/'familias.csv');f=f[f.stage=='Escalabilidad']
d=pd.read_csv(D/'dimensiones.csv');d=d[d.stage=='Escalabilidad'].copy()
sel=['M02','M08','M09','M12','M15','M17','M20','M21','M14']
colors=COLORS
markers=MARKERS
styles=STYLES
def save(fig,name):
 """Save the figure in the image formats used by the study."""
 finish_labels(fig)
 for ext in ['pdf','png']:fig.savefig(O/(name+'.'+ext),bbox_inches='tight')
 plt.close(fig);print(name,flush=True)


fig,axes=plt.subplots(3,1,figsize=(7.2,9),layout='constrained')
for ax,rho in zip(axes,[.1,.5,1.]):
 for k in sel:
  v=c[(c.family=='gaussian')&(c.m==c.n)&(c.fraction==rho)&(c.method==k)].sort_values('m')
  ax.plot(v.m,v.median_ms,marker=markers[k],ls=styles[k],color=colors[k],label=k,ms=5)
 ax.set_yscale('log');ax.set_xticks([1000,1500,2000]);ax.set_ylabel('Mediana (ms)');ax.set_title(f'Gaussiana prescrita; fracción {rho:g}');ax.grid(alpha=.2)
axes[0].legend(ncol=4,fontsize=9);axes[-1].set_xlabel('Dimensión cuadrada n')
save(fig,'escalabilidad_tiempos')

families=['gaussian','random_gaussian_full','random_uniform_full','random_rademacher_full','random_sparse_full','latms_geometric','latms_rank_deficient','column_permuted','hilbert','lotkin','kahan','grcar','vandermonde']
labels=['Gauss. prescrita','Normal completa','Uniforme','Signos estruct.','Dispersa estruct.','Espectro geom.','Espectro defic.','Columnas perm.','Hilbert','Lotkin','Kahan','Grcar','Vandermonde']
ids=ORDER
def heat(frame,key,cols,labels,val,name,title):
 """Draw the method-by-shape panel with the requested metric."""
 a=frame.pivot(index='method',columns=key,values=val).reindex(index=ids,columns=cols)
 if val=='hit':a=100*a;norm=plt.Normalize(0,100);cmap='YlGnBu'
 else:a=np.log2(a);lim=np.abs(a.to_numpy()).max();norm=TwoSlopeNorm(0,-lim,lim);cmap='RdBu'
 fig,ax=plt.subplots(figsize=(7.2,8.3),layout='constrained');im=ax.imshow(a,aspect='auto',cmap=cmap,norm=norm)
 for i in range(len(ids)):
  for j in range(len(cols)):
   v=a.iloc[i,j];v=0. if abs(v)<.05 else v
   dark=v>65 if val=='hit' else abs(v)>.65*lim
   ax.text(j,i,f'{v:.0f}' if val=='hit' else f'{v:.1f}',ha='center',va='center',fontsize=7,color='white' if dark else 'black')
 ax.set_xticks(range(len(cols)),labels,rotation=60,ha='right',fontsize=8);ax.set_yticks(range(len(ids)),ids,fontsize=9);ax.set_title(title);fig.colorbar(im,ax=ax,shrink=.6)
 save(fig,name)
heat(f,'family',families,labels,'hit','escalabilidad_familias','Escalabilidad: recuperación ideal por familia (%)')
d['shape']=d.m.astype(str)+'×'+d.n.astype(str)
shapes=['1000×1000','1500×1500','2000×2000','250×1000','1000×250','500×2000','2000×500']
heat(d,'shape',shapes,shapes,'G','escalabilidad_dimensiones','Escalabilidad: log₂ de aceleración por forma')


order=s.sort_values('weighted_hit',ascending=False).index;y=np.arange(len(order));v=s.loc[order]
fig,ax=plt.subplots(figsize=(7.2,8.2),layout='constrained')
ax.hlines(y,100*v.hit,100*v.weighted_hit,color='#aaaaaa',lw=1.3)
ax.scatter(100*v.hit,y,c='#1d6f96',marker='o',label='Carga completa (sin ponderar)')
ax.scatter(100*v.weighted_hit,y,c='#a35125',marker='s',label='Igual peso por familia y forma')
ax.set_yticks(y,order);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Recuperación del rango ideal (%)');ax.legend(fontsize=8,loc='lower left');ax.grid(axis='x',alpha=.2)
save(fig,'escalabilidad_ponderacion')


fig,ax=plt.subplots(figsize=(7.2,4.8),layout='constrained')
for k in ['M08','M09','M10','M16','M17','M21','M15']:
 r=s.loc[k];col=colors.get(k,'#555555')
 ax.errorbar(r.G,100*r.weighted_hit,xerr=[[max(0,r.G-r.G_low)],[max(0,r.G_high-r.G)]],yerr=[[max(0,100*(r.weighted_hit-r.H_low))],[max(0,100*(r.H_high-r.weighted_hit))]],fmt='o',color=col,capsize=3)
 ax.annotate(k,(r.G,100*r.weighted_hit),xytext=(5,7 if k!='M16' else -14),textcoords='offset points')
ax.axvline(1,c='gray',ls='--');ax.grid(alpha=.2);ax.set_xlabel('Aceleración G (mayor = más rápido)');ax.set_ylabel('Recuperación ponderada (%)');ax.set_title('Escalabilidad: cero pérdidas observadas frente a NumPy')
save(fig,'escalabilidad_equilibrio')
