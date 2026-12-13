"""Draw the family heatmap with exact endpoints for zero and perfect recovery."""
import sys; from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(ROOT))
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nomenclatura_articulo import ORDER as ids, finish_labels
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':180,'axes.titlesize':11})
f=pd.read_csv(ROOT/'analisis_25_metodos/familias.csv').query("stage=='Confirmacion'")
families=['gaussian','random_gaussian_full','random_uniform_full','random_rademacher_full','random_sparse_full','latms_geometric','latms_rank_deficient','column_permuted','hilbert','lotkin','kahan','grcar','pascal','vandermonde']
flabel=['Gauss. prescrita','Normal completa','Uniforme','Signos estruct.','Dispersa estruct.','Espectro geom.','Espectro defic.','Columnas perm.','Hilbert','Lotkin','Kahan','Grcar','Pascal','Vandermonde']
H=f.pivot(index='method',columns='family',values='hits').reindex(index=ids,columns=families)
N=f.pivot(index='method',columns='family',values='samples').reindex(index=ids,columns=families)
P=100*H/N
def txt(h,n):
    """Truncate to one decimal and protect the endpoint labels."""
    if h==n: return '100'
    if h==0: return '0'
    v=np.floor(1000*h/n)/10          # Reserve 0 and 100 for exact endpoints.
    return f'{max(v,0.1):.1f}'
fig,a=plt.subplots(figsize=(7.8,8.3),layout='constrained')
im=a.imshow(P,aspect='auto',cmap='YlGnBu',vmin=0,vmax=100)
a.set_xticks(range(len(flabel)),flabel,rotation=60,ha='right',fontsize=8);a.set_yticks(range(len(ids)),ids,fontsize=9)
for i in range(len(ids)):
    for j in range(len(families)):
        h,n=H.iloc[i,j],N.iloc[i,j]; v=P.iloc[i,j]
        a.text(j,i,txt(h,n),ha='center',va='center',fontsize=6.3,color='white' if v>65 else 'black',
               fontweight='bold' if 99<=v<100 else 'normal')
a.set_title('Familias: recuperación (%)');fig.colorbar(im,ax=a,shrink=.6)
finish_labels(fig)
out=ROOT/'figuras_revision'
for e in ('pdf','png'): fig.savefig(out/('familias_confirmacion_aciertos_1dec.'+e),bbox_inches='tight')
# Report misleading rounding near perfect recovery.
from nomenclatura_articulo import relabel
for i,m in enumerate(ids):
    for j,fam in enumerate(families):
        h,n=H.iloc[i,j],N.iloc[i,j]
        if h<n and round(100*h/n)==100: print(relabel(m),flabel[j],f'{h}/{n}',f'fallas={n-h}')
