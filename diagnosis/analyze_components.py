"""A's component diagnosis on six saved seed-10 runs; standard library only."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from analyze_image import metrics, write_csv


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def harmonic(a, b):
    if a < 0 or b < 0:
        raise ValueError('Expected nonnegative scores')
    return 2*a*b/(a+b) if a+b else 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--components', type=Path, default=Path('diagnosis/data/component_scores.csv'))
    p.add_argument('--images', type=Path, default=Path('diagnosis/data/image_scores.csv'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error('Choose a new output directory')
    images = {}
    for row in read(args.images):
        key = (row['category'], int(row['shot']), int(row['seed']), row['query_id'])
        if key in images:
            raise ValueError('Duplicate baseline key')
        images[key] = row
    groups = defaultdict(list)
    seen = set()
    max_error = 0.0
    exported = []
    for row in read(args.components):
        category, shot, seed = row['category'], int(row['shot']), int(row['seed'])
        key = (category, shot, seed, row['query_id'])
        if key in seen:
            raise ValueError('Duplicate component key')
        seen.add(key)
        source = images[key]
        zero = images[(category, 0, 10, row['query_id'])]
        if any(row[k] != source[k] or row[k] != zero[k] for k in ('label', 'query_relative_path')):
            raise ValueError('Label or path mismatch')
        v, t, q, m, final, saved = [float(row[k]) for k in
            ('visual_score', 'textual_score', 'pq_score', 'map_max', 'final_score', 'baseline_final_score')]
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in (v,t,q,m,final,saved)):
            raise ValueError('Invalid score')
        if final != saved or saved != float(source['original_score']) or m != float(source['map_max']):
            raise ValueError('Component/baseline mismatch')
        g = (v+t+q)/3
        reconstructed = harmonic(g, m)
        error = abs(reconstructed-final)
        max_error = max(max_error, error)
        if error > 2e-6:
            raise ValueError('Reconstruction mismatch')
        scores = dict(visual=v, textual=t, pq=q, visual_text_mean=(v+t)/2,
                      branch_mean=g, map_max=m, original_final=final,
                      reconstructed_harmonic=reconstructed, branch_map_arithmetic=(g+m)/2,
                      zero_original=float(zero['original_score']), zero_map_max=float(zero['map_max']))
        entry = dict(category=category, shot=shot, seed=seed, query_id=row['query_id'],
                     label=int(row['label']), reconstruction_error=error, **scores)
        groups[(category, shot, seed)].append(entry)
        exported.append(entry)
    expected = {(c,k,10) for c in ('screw','bottle','grid') for k in (2,4)}
    if set(groups) != expected:
        raise ValueError('Expected exactly six seed-10 runs')
    comparisons = []
    counts = {'screw':160, 'bottle':83, 'grid':78}
    for (category, shot, seed), rows in sorted(groups.items()):
        if len(rows) != counts[category]:
            raise ValueError('Unexpected query count')
        labels = [r['label'] for r in rows]
        original = metrics(labels, [r['original_final'] for r in rows])
        zero = metrics(labels, [r['zero_original'] for r in rows])
        for method in scores:
            values = [r[method] for r in rows]
            auc, pr, ap = metrics(labels, values)
            normal = [x for x,y in zip(values,labels) if y == 0]
            abnormal = [x for x,y in zip(values,labels) if y == 1]
            comparisons.append(dict(category=category,shot=shot,seed=seed,n=len(rows),method=method,
                I_AUROC_pct=auc*100,I_AUPR_pct=pr*100,I_AP_pct=ap*100,
                delta_AUROC_final_pp=(auc-original[0])*100,delta_AUPR_final_pp=(pr-original[1])*100,
                delta_AUROC_zero_pp=(auc-zero[0])*100,delta_AUPR_zero_pp=(pr-zero[1])*100,
                normal_mean=sum(normal)/len(normal),abnormal_mean=sum(abnormal)/len(abnormal)))
    args.out.mkdir(parents=True)
    write_csv(args.out/'component_comparison.csv',comparisons)
    write_csv(args.out/'per_image_components.csv',exported)
    audit = dict(passed=True,groups=len(groups),rows=len(exported),max_reconstruction_abs_error=max_error,
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (args.components,args.images)},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note='Seed10 development diagnosis; reconstructed arithmetic uses float64; no new localization predictions')
    (args.out/'checks.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(f'PASS: {len(groups)} groups, {len(exported)} images; reconstruction error {max_error:.3g}')


if __name__ == '__main__':
    main()
