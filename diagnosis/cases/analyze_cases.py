"""Read the private handoff locally. Only scalar diagnostics are exported."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def require(test, context):
    if not test:
        raise ValueError(context)


def localization(x, mask):
    """Non-interpolated pixel AP at exact thresholds, and tie-aware top 1%."""
    y, col = np.unravel_index(x.argmax(), x.shape)
    result = dict(peak_x=int(col), peak_y=int(y), peak=float(x.max()),
                  pixel_ap_pct='', top1_precision_pct='', peak_in_mask='')
    if not mask.any():
        return result
    ordered = np.sort(-x.ravel())
    levels, counts = np.unique(-x[mask], return_counts=True)
    precision = counts.cumsum() / np.searchsorted(ordered, levels, side='right')
    k = (x.size + 99)//100
    cut = -ordered[k-1]
    equal = (x == cut)
    fraction = (k - (x > cut).sum()) / equal.sum()
    hits = (mask & (x > cut)).sum() + fraction * (mask & equal).sum()
    result.update(pixel_ap_pct=float(100 * np.average(precision, weights=counts)),
                  top1_precision_pct=float(100 * hits/k), peak_in_mask=int(mask[y, col]))
    return result


def run(bundle, out):
    manifest = rows(bundle/'manifest.csv')
    require(manifest == rows(HERE/'manifest.csv'), 'manifest mismatch')
    checks = json.loads((HERE/'checks.json').read_text())
    assets = {a['query_id']: a['files'] for a in checks['per_case_assets']}
    req = {r['query_id']: r for r in rows(HERE.parent/'results/B_full/case_requests.csv')}
    require(len(manifest)==len(req)==14 and set(req)==set(assets)=={m['query_id'] for m in manifest},'IDs')
    comps = {r['query_id']: r for r in rows(HERE.parent/'results/A_components/per_image_components.csv')
             if r['shot']=='4' and r['seed']=='10'}
    require(len(comps)==321, 'comparison population')
    output = []
    for m in manifest:
        q = m['query_id']
        root = bundle/q
        require(all(m[f]==req[q][f] for f in ('label','reason','query_relative_path','category','shot','seed')),q)
        for f in assets[q].values():
            file = root/Path(f['path']).name
            require(hashlib.sha256(file.read_bytes()).hexdigest()==f['sha256'],file)
        size = int(m['image_width']),int(m['image_height'])
        with Image.open(root/'original.png') as im, Image.open(root/'mask.png') as gt:
            require(im.size==gt.size==size,q)
            mask = np.asarray(gt.convert('L').point(lambda p: 255 if p else 0)
                              .resize((518,518), Image.Resampling.BILINEAR)) > 127.5
        require(int(mask.any())==int(m['label']),q)
        row = dict(query_id=q,mask_pixels=int(mask.sum()))
        for mode in ('zero','few'):
            x = np.load(root/(mode+'_heatmap.npy'),allow_pickle=False)
            require(x.shape==(518,518) and x.dtype==np.float32 and np.isfinite(x).all(),q)
            require(float(x.min())==float(m[mode+'_min']) and float(x.max())==float(m[mode+'_max']),q)
            row.update({mode+'_'+k:v for k,v in localization(x,mask).items()})
        r = comps[q]
        peers = [p for p in comps.values() if p['category']==m['category'] and p['label']!=m['label']]
        row['opposite_n'] = len(peers)
        for col in ('zero_original','zero_map_max','branch_mean','map_max','original_final'):
            diff = np.array([float(r[col])-float(p[col]) for p in peers])
            sign = 1 if m['label']=='1' else -1
            row[col+'_credit'] = float(((np.sign(diff)*sign+1)/2).sum())
        row['rank_delta_pp'] = 100*(row['original_final_credit']-row['zero_original_credit'])/len(peers)
        require(abs(row['rank_delta_pp']-float(m['mean_delta_pp']))<1e-9,q)
        for col,source in [('zero_original','zero_score_01'),('original_final','few_score_01'),
                           ('zero_map_max','zero_max'),('map_max','few_max')]:
            require(abs(float(r[col])-float(m[source]))<1e-7,q)
        output.append(row)
    with out.open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(output[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(output)
    print('Verified 14 cases, asset hashes, labels, scores and pair credits.')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('bundle',type=Path)
    p.add_argument('--out',type=Path,default=HERE/'B_case_metrics.csv')
    args = p.parse_args()
    run(args.bundle,args.out)
