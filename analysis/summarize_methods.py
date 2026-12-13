"""Compute paired stage statistics. Use a shared bootstrap sample for all methods within each configuration."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent/'main_results'
SEED=20260917
B=2000
meta=json.loads((OUT/'database_audit.json').read_text(encoding='utf-8'))
cases=pd.read_csv(OUT/'matrices.csv',dtype={'seed':str})
c=cases[cases.status=='OK'].reset_index(drop=True)
data=np.load(OUT/'measurements.npz')
ns,ranks,state=data['ns'],data['rank'],data['state']
valid=(state==1).all(axis=2)
stable=valid & (np.ptp(ranks,axis=2)==0)
# Collapse repetitions within each matrix before aggregating configurations.
times=np.median(ns,axis=2)/1e6
times[~valid]=np.nan
rank=ranks[:,:,0].astype(float);rank[~stable]=np.nan
hit=stable & (rank==c.expected.to_numpy()[:,None])
NAMES=meta['methods']; IDS=[f'M{i+1:02}' for i in range(25)]
BASE=14
okids=np.flatnonzero(valid.all(axis=0))
assert len(okids)==25 and valid.all()
assert stable[:,okids].all()
expected=c.expected.to_numpy()[:,None]
gain=hit & ~hit[:,BASE,None]; loss=~hit & hit[:,BASE,None]
concord=stable & (rank==rank[:,BASE,None])
intracv=np.std(ns,axis=2,ddof=1)/np.maximum(np.mean(ns,axis=2),1)
intracv[~valid]=np.nan
configrows=[];summary=[];boots={};rng=np.random.default_rng(SEED)

def wilson(h,n):
    """Return the two-sided 95 percent Wilson interval for a hit count."""
    z=1.959963984540054; p=h/n; d=1+z*z/n
    center=(p+z*z/(2*n))/d; half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return center-half,center+half

for stage in ['Exploracion','Principal','Confirmacion','Escalabilidad']:
    ix=np.flatnonzero(c.stage.to_numpy()==stage)
    sub=c.iloc[ix]
    ndim=len(sub[['m','n']].drop_duplicates())
    groups=sub.groupby(['family','m','n','fraction'],sort=True).groups
    fcounts=sub.groupby(['m','n']).family.nunique().to_dict()
    fractions=sub.groupby(['m','n','family']).fraction.nunique().to_dict()
    weights={}
    glog=np.zeros(25); weightedhit=np.zeros(25)
    bootlog=np.zeros((B,len(okids))); boothit=np.zeros_like(bootlog); boottotal=np.zeros_like(bootlog)
    for key,indices in groups.items():
        ids=np.asarray(indices); family,m,n,fraction=key
        # Split each shape weight equally among its families and then fractions.
        w=1/ndim/fcounts[(m,n)]/fractions[(m,n,family)]
        weights[key]=w
        t=times[ids]; hh=hit[ids]; rr=rank[ids]
        med=np.nanmedian(t[:,okids],axis=0)
        speed=np.median(t[:,BASE])/med
        glog[okids]+=w*np.log(speed)
        weightedhit+=w*hh.mean(axis=0)
        if stage in ['Confirmacion','Escalabilidad']:
            # Resample matrix indices jointly across methods, preserving the pairing.
            draw=rng.integers(0,len(ids),size=(B,len(ids)))
            bt=np.median(t[:,okids][draw],axis=1)
            bh=hh[:,okids][draw].mean(axis=1)
            posbase=list(okids).index(BASE)
            bootlog+=w*np.log(bt[:,posbase,None]/bt)
            boothit+=w*bh
            boottotal+=(ns[ids][:,okids].sum(axis=2)/1e9)[draw].sum(axis=1)
        for j in range(25):
            tv=t[:,j]; good=valid[ids,j]
            fields=dict(stage=stage,family=family,m=m,n=n,fraction=fraction,method=IDS[j],name=NAMES[j],samples=len(ids),weight=w,
                valid=int(good.sum()),hits=int(hh[:,j].sum()),hit=float(hh[:,j].mean()),gains=int(gain[ids,j].sum()),losses=int(loss[ids,j].sum()),
                concordance=int(concord[ids,j].sum()),sub=int(np.sum(rr[:,j]<expected[ids,0])),over=int(np.sum(rr[:,j]>expected[ids,0])))
            lo,hi=wilson(fields['hits'],len(ids));fields.update(wilson_low=lo,wilson_high=hi)
            if good.any():
                x=tv[good]; modes,counts=np.unique(x,return_counts=True);freq=counts.max()
                fields.update(mean_ms=float(x.mean()),median_ms=float(np.median(x)),sd_ms=float(x.std(ddof=1)),q25_ms=float(np.quantile(x,.25)),q75_ms=float(np.quantile(x,.75)),min_ms=float(x.min()),max_ms=float(x.max()),
                              speed=float(np.median(t[:,BASE])/np.median(x)),mae=float(np.mean(np.abs(rr[:,j]-expected[ids,0]))),within_cv_median=float(np.median(intracv[ids,j])),
                              mode_ms=float(modes[counts.argmax()]) if freq>1 and (counts==freq).sum()==1 else None,mode_frequency=int(freq))
            configrows.append(fields)
    assert abs(sum(weights.values())-1)<1e-12
    for j in range(25):
        good=valid[ix,j]; x=times[ix,j][good]
        row=dict(stage=stage,method=IDS[j],name=NAMES[j],n=len(ix),valid=int(good.sum()),hits=int(hit[ix,j].sum()),hit=hit[ix,j].mean(),weighted_hit=weightedhit[j],
                 gains=int(gain[ix,j].sum()),losses=int(loss[ix,j].sum()),concordance=concord[ix,j].mean(),
                 sub=int(np.sum(rank[ix,j]<expected[ix,0])),over=int(np.sum(rank[ix,j]>expected[ix,0])))
        if good.any():
            row.update(G=float(np.exp(glog[j])),mean_ms=x.mean(),median_ms=np.median(x),sd_ms=x.std(ddof=1),total_s=ns[ix,j,:].sum()/1e9,
                       within_cv_median=np.median(intracv[ix,j]),within_cv_p95=np.quantile(intracv[ix,j],.95),mae=np.mean(np.abs(rank[ix,j]-expected[ix,0])))
            if stage in ['Confirmacion','Escalabilidad']:
                k=list(okids).index(j)
                lo,hi=np.quantile(np.exp(bootlog[:,k]),[.025,.975]); hlo,hhi=np.quantile(boothit[:,k],[.025,.975])
                row.update(G_low=lo,G_high=hi,H_low=hlo,H_high=hhi)
        summary.append(row)
    if stage in ['Confirmacion','Escalabilidad']:np.savez_compressed(OUT/('bootstrap_confirmation.npz' if stage == 'Confirmacion' else 'bootstrap_scalability.npz'),G=np.exp(bootlog),H=boothit,T=boottotal,methods=np.array(IDS)[okids])
    print('Etapa analizada:',stage,flush=True)

config=pd.DataFrame(configrows);summ=pd.DataFrame(summary)
config.to_csv(OUT/'configurations.csv',index=False)
summ.to_csv(OUT/'stage_summary.csv',index=False)
for dims,file in [(['stage','family','method'],'families'),(['stage','m','n','method'],'dimensions'),(['stage','fraction','method'],'fractions')]:
    tmp=config[config.valid>0].copy()
    if file=='fractions':tmp=tmp[tmp.family.isin(['gaussian','latms_rank_deficient','column_permuted'])]
    tmp['log_speed']=np.log(tmp.speed)
    ag=tmp.groupby(dims).agg(G=('log_speed',lambda x:np.exp(x.mean())),hit=('hit','mean'),samples=('samples','sum'),hits=('hits','sum'),gains=('gains','sum'),losses=('losses','sum'),concordance=('concordance','sum'),median_ms=('median_ms','median'),mae=('mae','mean')).reset_index()

    if file=='dimensions':
        strat=tmp.groupby(['stage','m','n','method','family'])[['log_speed','hit']].mean().groupby(dims).mean().reset_index()
        ag=ag.drop(columns=['G','hit']).merge(strat,on=dims);ag['G']=np.exp(ag.pop('log_speed'))
    ag.to_csv(OUT/(file+'.csv'),index=False)


flat=c.loc[c.index.repeat(25),['id','stage','family','m','n','fraction','sample','expected']].reset_index(drop=True)
flat['method']=np.tile(IDS,len(c));flat['rank']=rank.ravel();flat['median_ms']=times.ravel();flat['hit']=hit.ravel();flat['within_cv']=intracv.ravel()
flat.to_csv(OUT/'per_matrix_analysis.csv.gz',index=False,compression='gzip')
info=dict(seed_bootstrap=SEED,bootstrap_replicates=B,valid_methods=25,matrices=len(c),recorded=int(state.size),numeric_calls=int((state==1).sum()),missing_method=None,unstable=int((valid & ~stable).sum()),
          positive_times=bool((ns[state==1]>0).all()))
(OUT/'statistics.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
print(summ[summ.stage=='Confirmacion'][['method','hits','weighted_hit','G','G_low','G_high','gains','losses','concordance']].to_string(index=False),flush=True)
