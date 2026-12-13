"""Render paired variant contrasts and leave-one-family-out sensitivity for the pairs specified in the article."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
D = ROOT/'revision_profunda'
OUT = ROOT/'figuras_revision'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,
                     'savefig.dpi':180,'axes.spines.top':False,'axes.spines.right':False})
v = pd.read_csv(D/'contrastes_variantes.csv')
fig, axes = plt.subplots(2,2,figsize=(10,8),layout='constrained')
for axrow,stage,title in zip(axes,['Confirmacion','Escalabilidad'],['Confirmación','Escalabilidad']):
    q=v[v.stage==stage].reset_index(drop=True); y=np.arange(len(q))
    axrow[0].barh(y,q.gains,color='#238b70',label='Ganancias frente a la base')
    axrow[0].barh(y,-q.losses,color='#d45a49',label='Pérdidas frente a la base')
    axrow[0].set_yticks(y,q.base+' → '+q.variant);axrow[0].invert_yaxis()
    axrow[0].set_xlabel('Número de matrices');axrow[0].set_title(title+': cambio de aciertos')
    axrow[0].axvline(0,color='black',lw=.8)
    axrow[1].errorbar(q.ratio_G,y,xerr=[np.maximum(0,q.ratio_G-q.ratio_G_low),np.maximum(0,q.ratio_G_high-q.ratio_G)],
                     fmt='o',color='#0072b2',capsize=3)
    axrow[1].set_yticks(y,q.base+' → '+q.variant);axrow[1].invert_yaxis()
    axrow[1].set_xscale('log');axrow[1].set_xticks([.25,.5,1,2,5,10],['0,25','0,5','1','2','5','10'])
    axrow[1].axvline(1,color='black',ls='--',lw=1)
    axrow[1].set_xlabel('G de variante / G de base (> 1: más rápida)')
    axrow[1].set_title(title+': cambio de velocidad')
    for ax in axrow:ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
axes[0,0].legend(fontsize=8,loc='lower right')
for ext in ['pdf','png']:fig.savefig(OUT/('contrastes_variantes.'+ext),bbox_inches='tight')
plt.close(fig)

df=pd.read_csv(D/'sensibilidad_familias.csv')
flabel=dict(zip(['gaussian','random_gaussian_full','random_uniform_full','random_rademacher_full',
                'random_sparse_full','latms_geometric','latms_rank_deficient','column_permuted',
                'hilbert','lotkin','kahan','grcar','pascal','vandermonde'],
               ['Gauss. prescrita','Normal completa','Uniforme','Signos estruct.','Dispersa estruct.',
                'Espectro geom.','Espectro defic.','Columnas perm.','Hilbert','Lotkin','Kahan','Grcar','Pascal','Vandermonde']))
fig,axes=plt.subplots(1,2,figsize=(9,6),layout='constrained')
for ax,stage,title in zip(axes,['Confirmacion','Escalabilidad'],['Confirmación: M21 / M11','Escalabilidad: M17 / M21']):
    q=df[df.stage==stage].set_index('omitted').reindex([k for k in flabel if k in set(df[df.stage==stage].omitted)])
    y=np.arange(len(q));ax.hlines(y,1,q.ratio,color='#bbbbbb')
    ax.scatter(q.ratio,y,c=np.where(q.ratio>=1,'#0072b2','#d55e00'),s=35)
    ax.set_yticks(y,[flabel[k] for k in q.index]);ax.invert_yaxis()
    ax.axvline(1,color='black',ls='--',lw=1);ax.set_title(title)
    ax.set_xlabel('Cociente de G al omitir la familia indicada')
    ax.grid(axis='x',alpha=.2)
for ext in ['pdf','png']:fig.savefig(OUT/('sensibilidad_familias.'+ext),bbox_inches='tight')
plt.close(fig)
print('Figuras adicionales: contrastes_variantes y sensibilidad_familias',flush=True)
