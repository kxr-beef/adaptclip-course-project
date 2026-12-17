"""Export paired raw/percentage tables after evaluate.py completes."""
from pathlib import Path
import json, csv, statistics, sys

folder=Path(sys.argv[1] if len(sys.argv)>1 else 'evaluation_outputs/run')
rows=json.loads((folder/'results.json').read_text())
if len(rows)!=16 or len({r['group'] for r in rows})!=16:
    raise ValueError('Incomplete experiment')
metrics=['I_AUROC','I_AUPR','P_AUROC','P_AUPR','I_AP','P_AP',
         'old_I_AUROC','old_I_AP','old_P_AUROC','old_P_AP',
         'nearest_P_AUROC','nearest_P_AUPR','nearest_P_AP']
def write(name, records):
    with (folder/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    (folder/(name+'.json')).write_text(json.dumps(records,indent=2,allow_nan=False))

summary=[]
for k in [1,2,4]:
    group=[r for r in rows if r['shot']==k]
    if sorted(r['seed'] for r in group)!=[10,20,30,40,50]:
        raise ValueError('Invalid seeds')
    record=dict(shot=k,n=5)
    for m in metrics:
        values=[r[m] for r in group]
        avg=statistics.mean(values)
        sd=statistics.stdev(values)
        record[m+'_mean_pct']=avg*100
        record[m+'_sd_pp']=sd*100
        record[m+'_mean']=avg
        record[m+'_sd']=sd
    summary.append(record)
write('summary',summary)
export=[]
for r in rows:
    line={m:r[m] for m in ('group','seed','shot')}
    line.update({m+'_pct':100*r[m] for m in metrics})
    line.update(I_AUPR_minus_old_AP_pp=100*(r['I_AUPR']-r['old_I_AP']),
                P_AUPR_minus_old_AP_pp=100*(r['P_AUPR']-r['old_P_AP']),
                P_mask_effect_AP_pp=100*(r['P_AP']-r['nearest_P_AP']),
                P_curve_effect_pp=100*(r['P_AUPR']-r['P_AP']))
    line.update(r)
    export.append(line)
write('per_group',export)
for s in summary:
    print(s['shot'], *(f"{m} {s[m+'_mean_pct']:.5f}±{s[m+'_sd_pp']:.5f}" for m in metrics[:10]))
