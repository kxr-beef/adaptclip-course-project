"""Independent rank audit and label-specific degradation rates for B_full."""
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent
OUT = D / 'results/B_full'


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def check(ok, context):
    if not ok:
        raise ValueError(context)


def key(r):
    return r['category'], int(r['shot']), int(r['seed'])


def compare(a, b):
    return ((a > b) - (a < b)) / 2 + .5


def audit():
    manifest = json.loads((D/'data/manifest.json').read_text())
    for name, file in manifest['tables'].items():
        check(hashlib.sha256((D/'data'/name).read_bytes()).hexdigest() == file['sha256'], name)
    groups = defaultdict(dict)
    for r in read(D/'data/image_scores.csv'):
        groups[key(r)][r['query_id']] = r
    detail = {(key(r), r['query_id']): r for r in read(OUT/'reference_disagreement.csv')}
    pairs = {key(r): r for r in read(OUT/'pair_changes.csv')}
    slots = defaultdict(set)
    for r in read(D.parent/'fusion_inputs/records/reference_positions.csv'):
        slots[key(r)].add(r['reference_id'])
    refs = {(r['reference_id'],r['query_id']): float(r['score'])
            for r in read(D/'data/single_reference_scores.csv')}
    cases = read(OUT/'case_requests.csv')
    check(len(groups)==30 and len(pairs)==27 and len(detail)==1926, 'coverage')
    history = defaultdict(list)
    strata = defaultdict(list)
    for k, report in pairs.items():
        c, shot, seed = k
        base, few = groups[c,0,10], groups[k]
        pos = {q for q,r in few.items() if r['label']=='1'}
        neg = set(few)-pos
        changes = defaultdict(list)
        diffs = []
        for i in pos:
            for j in neg:
                z, f = [compare(float(t[i]['original_score']),float(t[j]['original_score']))
                        for t in (base,few)]
                diffs.append(f-z)
                changes[i].append(f-z)
                changes[j].append(f-z)
        for name, value in [('improved',sum(x>0 for x in diffs)),
                            ('degraded',sum(x<0 for x in diffs)),('unchanged',diffs.count(0))]:
            check(int(report[name])==value,(k,name))
        check(abs(statistics.mean(diffs)*100-float(report['delta_pp']))<1e-10,k)
        avg = {q: statistics.mean(v)*100 for q,v in changes.items()}
        for q,v in avg.items():
            label = int(few[q]['label'])
            history[c,label,q,few[q]['query_relative_path']].append((shot,seed,v))
            if shot==1:
                continue
            row = detail[k,q]
            check(abs(float(row['mean_delta_pp'])-v)<1e-10,(k,q))
            values = [refs[r,q] for r in slots[k]]
            if len(values)<2:
                check(not row['ref_sd_01'] and row['band']=='missing',q)
            else:
                check(math.isclose(statistics.stdev(values),float(row['ref_sd_01'])),q)
            strata[c,shot,seed,label,row['band']].append(v)
        if (shot,seed)==(4,10):
            expected = []
            for pool in (neg,pos):
                expected.extend(sorted((q for q in pool if avg[q]<0),key=lambda q:(avg[q],q))[:2])
                expected.extend(sorted((q for q in pool if avg[q]>0),key=lambda q:(-avg[q],q))[:1])
            actual = [r for r in cases if key(r)==k]
            check(expected==[r['query_id'] for r in actual],(c,'selection'))
            for r in actual:
                src = few[r['query_id']]
                check(all(src[x]==r[x] for x in ('label','query_relative_path')),r)
    table = []
    for (c,y,q,path),records in sorted(history.items()):
        check(len(records)==9,q)
        values = [x[2] for x in records]
        table.append(dict(category=c,label=y,query_id=q,query_relative_path=path,
                          degraded_groups=sum(v<0 for v in values),improved_groups=sum(v>0 for v in values),
                          tied_groups=values.count(0),mean_delta_pp=statistics.mean(values),
                          **{f'shot{s}_seed{t}_pp':v for s,t,v in records}))
    write('image_rank_history.csv',table)
    data = []
    for (c,s,t,y,band),vs in sorted(strata.items()):
        n = sum(v<0 for v in vs)
        data.append(dict(category=c,shot=s,seed=t,label=y,band=band,n=len(vs),degraded=n,
                         degraded_pct=100*n/len(vs),mean_delta_pp=statistics.mean(vs)))
    write('label_rates.csv',data)
    return data


def figure(data):
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="444" viewBox="0 0 920 444">',
             '<rect width="920" height="444" fill="#fafbf9"/>',
             '<g font-family="sans-serif" fill="#193149" font-size="15">',
             '<text x="28" y="38" font-size="23" font-weight="bold">参考分歧与逐图排序退化率</text>',
             '<text x="28" y="68">每档按图次计算，分母为该类别、标签和分歧档的记录数。仅含可计算分歧的 17 组。</text>']
    for i,(c,y) in enumerate((c,y) for c in ('screw','grid','bottle') for y in (0,1)):
        h = 144+45*i
        lines.append(f'<text x="28" y="{h}">{c} · {"正常" if not y else "异常"}</text>')
        for j,band in enumerate(('low','mid','high')):
            rows = [r for r in data if r['category']==c and r['label']==y and r['band']==band]
            count = sum(r['degraded'] for r in rows)
            n = sum(r['n'] for r in rows)
            pct = 100*count/n
            x = 190+j*238
            if not i:
                lines.append(f'<text x="{x}" y="105" font-weight="bold">{"低中高"[j]}分歧</text>')
            lines.append(f'<text x="{x}" y="{h}">{pct:.1f}%  ({count}/{n})</text>')
            lines.append(f'<rect x="{x}" y="{h+6}" width="194" height="6" fill="#dfe7e8"/>')
            lines.append(f'<rect x="{x}" y="{h+6}" width="{1.94*pct:.2f}" height="6" fill="#11776d"/>')
    lines.append('<text x="28" y="423" font-size="14">分歧档在每个实验组内划分。同一张图可出现多次，标签只用于诊断。</text></g></svg>')
    (OUT/'label_rates.svg').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    figure(audit())
    print('Verified input hashes, 27 pair summaries, 1,926 image changes and SDs, and fixed case IDs.')
