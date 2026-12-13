"""Compare nine fixed base and variant pairs. Reweight retained families after each leave-one-family-out omission."""
from pathlib import Path
import json
from run_analysis import configure
configure()
import numpy as np
import pandas as pd
from method_labels import IDS

ROOT = Path(__file__).resolve().parent
D = ROOT / 'main_results'
OUT = ROOT / 'comparisons'
OUT.mkdir(exist_ok=True)
s = pd.read_csv(D / 'stage_summary.csv')
c = pd.read_csv(D / 'configurations.csv')
cases = pd.read_csv(D / 'matrices.csv')
cases = cases[cases.status == 'OK'].reset_index(drop=True)
raw = np.load(D / 'measurements.npz')
ranks = raw['rank'][:, :, 0]
assert (np.ptp(raw['rank'], axis=2) == 0).all()
hits = ranks == cases.expected.to_numpy()[:, None]
pairs = [('M05','M16'), ('M04','M17'), ('M12','M21'), ('M07','M20'),
         ('M18','M19'), ('M11','M22'), ('M22','M23'), ('M13','M24'), ('M24','M25')]
rows = []
report = {}
sensitivity = []
for stage in ['Confirmacion','Escalabilidad']:
    q = s[s.stage == stage].set_index('method')
    mask = (cases.stage == stage).to_numpy()
    boot = np.load(D / ('bootstrap_confirmation.npz' if stage == 'Confirmacion' else 'bootstrap_scalability.npz'))
    for base, var in pairs:
        a,b = int(base[1:])-1,int(var[1:])-1
        gains = int((hits[mask,b] & ~hits[mask,a]).sum())
        losses = int((~hits[mask,b] & hits[mask,a]).sum())
        br = boot['G'][:,b] / boot['G'][:,a]
        rows.append(dict(stage=stage, base=IDS[base], variant=IDS[var],
                         gains=gains, losses=losses, delta_hits=gains-losses,
                         ratio_G=float(q.loc[var,'G']/q.loc[base,'G']),
                         ratio_G_low=float(np.quantile(br,.025)),
                         ratio_G_high=float(np.quantile(br,.975)),
                         ratio_T=float(q.loc[var,'total_s']/q.loc[base,'total_s'])))

    cc = c[c.stage == stage].copy()
    eligible = q[(q.losses == 0) & ~q.index.isin(['M01','M14','M15'])].index.tolist()
    winners = {}
    # Hold the eligible set fixed while rebalancing the remaining families.
    for omit in cc.family.unique():
        keep = cc[cc.family != omit].copy()
        keep['log_speed'] = np.log(keep.speed)
        scores = keep.groupby(['method','m','n','family']).log_speed.mean()
        scores = scores.groupby(['method','m','n']).mean().groupby('method').mean()
        winners[omit] = IDS[scores.loc[eligible].idxmax()]
        leading, alternative = ('M21','M09') if stage == 'Confirmacion' else ('M17','M21')
        sensitivity.append(dict(stage=stage,omitted=omit,leading=IDS[leading],alternative=IDS[alternative],
                                ratio=float(np.exp(scores[leading]-scores[alternative]))))
    report[stage] = {'winner_without_one_family_fixed_eligible':winners,
                    'eligible': [IDS[k] for k in eligible]}
    print(stage)
    print(q[['hit','weighted_hit','G','total_s','gains','losses']].rename(index=IDS).round(4).to_string())
pd.DataFrame(rows).to_csv(OUT / 'variant_contrasts.csv', index=False)
pd.DataFrame(sensitivity).to_csv(OUT / 'family_sensitivity.csv', index=False)
(OUT / 'sensitivity.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
pd.DataFrame([{'id_datos':k,'id_articulo':v} for k,v in IDS.items()]).to_csv(OUT/'identifiers.csv',index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
print(json.dumps(report,ensure_ascii=False))
