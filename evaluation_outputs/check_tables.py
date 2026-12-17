"""Independent consistency checks for exported tables and real pixel subsets."""
import json, csv, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, auc
from evaluate import root, out, read, metrics, check
rows=read(out/'per_group.json')
summary=read(out/'summary.json')
old=read(root/'records/汇总指标.json')
for name,values in [('per_group',rows),('summary',summary)]:
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:
        check(list(csv.DictReader(f))==[{k:str(v) for k,v in row.items()} for row in values],name)
for r in summary:
    shot=r['shot']
    for field in r:
        if not field.endswith('_mean_pct'):
            continue
        m=field[:-9]
        vals=[x[m]*100 for x in rows if x['shot']==shot]
        np.testing.assert_allclose([np.mean(vals),np.std(vals,ddof=1)],[r[field],r[m+'_sd_pp']],rtol=0,atol=1e-10)
        if m.startswith('old_'):
            ref=old[str(shot)][m[4:]]
            np.testing.assert_allclose([np.mean(vals),np.std(vals,ddof=1)],[ref['mean'],ref['std']],rtol=0,atol=1e-10)
print('CSV/JSON, means, sample SD and original summaries OK')
y=np.load(root/'masks_official_bilinear.npy',mmap_mode='r')[0].ravel()
diff=[]
for row in rows:
    s=np.load(root/'predictions'/row['group']/'maps.npy',mmap_mode='r')[0].ravel()
    p,r,_=precision_recall_curve(y,s)
    expected=[roc_auc_score(y,s),auc(r,p),average_precision_score(y,s)]
    diff.append(max(abs(np.array(list(metrics(y,s).values()))-expected)))
check(max(diff)<1e-12,diff)
print('sklearn vs NumPy, first full map in each of 16 groups, max absolute error:',max(diff))
