"""B: rank changes and independent-reference disagreement. Python 3.9+, stdlib."""
import argparse
import csv
import hashlib
import json
import math
import statistics as st
import subprocess
import sys
from collections import defaultdict
from itertools import groupby, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / 'server_baselines/run/per_group.csv'
META = ROOT / 'server_baselines/provenance/meta.json'
FUSION = ROOT / 'fusion_inputs'
SLOTS = FUSION / 'records/reference_positions.csv'
MAE = FUSION / 'records/distributions/group_reference_disagreement.json'
SAMPLE = {('screw', 0, 10), ('screw', 4, 10)}
TOL_PP = 1e-6


def require(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def read(path, fields=''):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = set(fields.split()) - set(reader.fieldnames or [])
        require(not missing, f'{path}: missing {missing}')
        rows = list(reader)
        require(rows and all(None not in r and None not in r.values() for r in rows), path)
        return rows


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def key(r):
    return r['category'], int(r['shot']), int(r['seed'])


def identity(k):
    return dict(zip(('category', 'shot', 'seed'), k))


def index():
    base = {key(r): r for r in read(BASE)}
    cats = ['screw', 'grid', 'bottle']
    expected = set(product(cats, (1, 2, 4), (10, 20, 30))) | set(product(cats, [0], [10]))
    require(set(base) == expected, 'baseline groups')
    slots = defaultdict(list)
    paths = {}
    for r in read(SLOTS):
        k, ref = key(r), r['reference_id']
        require(ref.startswith(k[0]+'__') and int(r['position_1based']) == len(slots[k])+1, r)
        require(paths.setdefault(ref, r['reference_path']) == r['reference_path'], ref)
        slots[k].append(ref)
    stats = {key(r): r for r in json.loads(MAE.read_text())}
    require(set(slots) == set(stats) == {k for k in base if k[1] >= 2}, 'reference groups')
    require(len(paths) == 32 and sum(map(len, slots.values())) == 54, 'scope')
    for k, refs in slots.items():
        require(len(refs) == k[1] and stats[k]['ordering'] == refs, k)
        require([paths[r] for r in refs] == json.loads(base[k]['references']), k)
    return base, slots, paths, stats


def preview(base, slots, stats):
    rows = []
    for k, b in base.items():
        c, shot, _ = k
        if not shot:
            continue
        z = base[c, 0, 10]
        n = int(b['normal_count'])*int(b['anomalous_count'])
        d = float(b['I-AUROC_pct']) - float(z['I-AUROC_pct'])
        net = round(n*d/50)/2
        require(abs(100*net/n-d) < TOL_PP, k)
        rows.append(dict(**identity(k), pairs=n, zero_pct=z['I-AUROC_pct'],
                         few_pct=b['I-AUROC_pct'], delta_pp=d, net_pair_credit=net,
                         unique_refs=len(set(slots.get(k, []))) if shot > 1 else 1,
                         pairwise_image_mae_01=stats.get(k, {}).get('mean_pair_image_score_mae')))
    return rows


def metrics(labels, scores):
    """Descending thresholds, one block per tie, PR starts at (recall=0, precision=1)."""
    pos = sum(labels)
    neg = len(labels)-pos
    if not pos or not neg:
        return None, None
    tp = fp = 0
    credit = area = 0.
    for _, block in groupby(sorted(zip(scores, labels), reverse=True), lambda t: t[0]):
        ys = [y for _, y in block]
        p, n = sum(ys), ys.count(0)
        before = tp/(tp+fp) if tp+fp else 1.
        credit += p*(neg-fp-n/2)
        tp += p
        fp += n
        area += p*(before+tp/(tp+fp))/2
    return 100*credit/(pos*neg), 100*area/pos


def score(v):
    x = float(v)
    require(0 <= x <= 1, f'invalid score {v}')
    return x


def inputs(folder, base, slots, paths, sample):
    images = read(folder/'image_scores.csv',
                  'category shot seed query_id label original_score map_max top_0p1_mean top_0p5_mean top_1_mean')
    path = next((p for p in ('query_relative_path', 'relative_path', 'image_relative_path',
                             'dataset_relative_path', 'query_path', 'img_path') if p in images[0]), None)
    require(path, '缺少测试图相对路径列，建议 query_relative_path')
    groups = defaultdict(list)
    for row in images:
        groups[key(row)].append(row)
    require(set(groups) == (SAMPLE if sample else set(base)), 'group coverage')
    meta = json.loads(META.read_text())['test']
    audit, data, needed = [], {}, set()
    for k in sorted(groups):
        c, shot, seed = k
        rows = groups[k]
        ids = [r['query_id'] for r in rows]
        seq = [r[path] for r in rows]
        labels = [int(r['label']) for r in rows]
        require(len(set(ids)) == len(set(seq)) == len(rows) == int(base[k]['query_count'])
                and all(i.strip() for i in ids), (k, 'IDs'))
        require(seq == [t['img_path'] for t in meta[c]] and labels == [t['anomaly'] for t in meta[c]], (k,'meta'))
        order = json.loads((FUSION/'query_order'/f'{c}.json').read_text())
        require([p.split('/'+c+'/test/')[-1] for p in order] ==
                [p[len(c+'/test/'):] for p in seq], (k, 'query order'))
        if shot:
            require(ids == data[c, 0, 10][0], (k,'ID order'))
        scores = [score(r['original_score']) for r in rows]
        for r in rows:
            top = [score(r[f]) for f in ('map_max','top_0p1_mean','top_0p5_mean','top_1_mean')]
            require(all(a+1e-6 >= b for a,b in zip(top,top[1:])), (k,r['query_id'],'top means'))
        roc, pr = metrics(labels, scores)
        dr = roc-float(base[k]['I-AUROC_pct'])
        dp = pr-float(base[k]['I-AUPR_pct'])
        require(max(abs(dr), abs(dp)) <= TOL_PP, (k,'metric error pp',dr,dp))
        audit.append(dict(**identity(k), n=len(ids), I_AUROC_pct=roc, I_AUPR_pct=pr,
                          roc_error_pp=dr, aupr_error_pp=dp))
        data[k] = ids, labels, scores, seq
        needed.update(product([c], ids, slots.get(k, [])))
    refs = {}
    for r in read(folder/'single_reference_scores.csv',
                  'category query_id reference_id reference_relative_path score'):
        ref = r['reference_id']
        t = r['category'], r['query_id'], ref
        require(t in needed and t not in refs and paths[ref] == r['reference_relative_path'], t)
        refs[t] = score(r['score'])
    require(set(refs) == needed, f'missing references: {len(needed-set(refs))}')
    return data, refs, audit


def wins(a, b):
    return 1 if a > b else .5 if a == b else 0


def pairs(labels, zero, few, emit=None):
    normal = [i for i,y in enumerate(labels) if not y]
    abnormal = [i for i,y in enumerate(labels) if y]
    sums = [0.]*len(labels)
    counts = {d:0 for d in (-1,-.5,0,.5,1)}
    for i,j in product(abnormal, normal):
        z, f = wins(zero[i],zero[j]), wins(few[i],few[j])
        d = f-z
        counts[d] += 1
        sums[i] += d
        sums[j] += d
        if emit:
            emit(i,j,z,f,d)
    n = sum(counts.values())
    gain = counts[1]+counts[.5]/2
    loss = counts[-1]+counts[-.5]/2
    means = [100*v/(len(normal) if y else len(abnormal)) for v,y in zip(sums,labels)]
    return dict(pairs=n, improved=counts[1]+counts[.5], degraded=counts[-1]+counts[-.5],
                unchanged=counts[0], half_up=counts[.5], half_down=counts[-.5],
                gain_credit=gain, loss_credit=loss, delta_pp=100*(gain-loss)/n), means


def disagreement(refs, values):
    unique = list(dict.fromkeys(refs))
    return st.stdev(values[r] for r in unique) if len(unique) >= 2 else None


def bins(values):
    """Nearest-rank cutoffs. An entire tie goes into the same interval."""
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return ['missing']*len(values)
    a, b = (xs[math.ceil(len(xs)*q/3)-1] for q in (1,2))
    return ['missing' if v is None else 'low' if v<=a else 'mid' if v<=b else 'high' for v in values]


def summarize(k, labels, zero, few, changes, sd):
    tags = bins(sd)
    out = []
    for tag in ('low','mid','high','missing'):
        idx = [i for i,t in enumerate(tags) if t==tag]
        if not idx:
            continue
        ys = [labels[i] for i in idx]
        z,f = [metrics(ys,[s[i] for i in idx])[0] for s in (zero,few)]
        vals = [sd[i] for i in idx if sd[i] is not None]
        by_label = {}
        for y in (0,1):
            ds = [changes[i] for i in idx if labels[i]==y]
            by_label[f'label{y}_mean_delta_pp'] = st.mean(ds) if ds else None
        out.append(dict(**identity(k), band=tag, actual_bands=len(set(tags)-{'missing'}),
                        n=len(idx), anomalous=sum(ys), anomaly_rate_pct=100*st.mean(ys),
                        min_sd_01=min(vals,default=None), max_sd_01=max(vals,default=None),
                        mean_delta_pp=st.mean(changes[i] for i in idx),
                        degraded_pct=100*sum(changes[i]<0 for i in idx)/len(idx),
                        zero_within_auc_pct=z, few_within_auc_pct=f, **by_label))
    return tags,out


def cases(rows):
    chosen, absent = [], []
    for y,sign in product((0,1),(-1,1)):
        take = 2 if sign<0 else 1
        options = sorted((r for r in rows if r['label']==y and sign*r['mean_delta_pp']>0),
                         key=lambda r:(-sign*r['mean_delta_pp'],r['query_id']))
        reason = ('正常图排名' if y==0 else '异常图排名')+('上升' if (y==0)==(sign<0) else '下降')
        if len(options)<take:
            absent.append(f'label={y} {reason} {len(options)}/{take}')
        chosen.extend(dict(**r,reason=reason) for r in options[:take])
    return chosen,absent


def plot(path, rows):
    """Each row shares a symmetric zero-centred scale. Missing SD is grey."""
    groups = sorted(set(key(r) for r in rows))
    bound = max(1, math.ceil(max(abs(r['mean_delta_pp']) for r in rows)))
    height = 90+34*len(groups)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="820" height="{height}" viewBox="0 0 820 {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="sans-serif" font-size="14" fill="#15334a">',
             '<text x="16" y="23">Mean per-image rank change (pp) by reference SD</text>']
    for name,col,x in zip(('low','mid','high','missing'),('#087669','#b65a00','#654bad','#666'),(380,470,560,650)):
        lines.append(f'<circle cx="{x}" cy="18" r="5" fill="{col}"/><text x="{x+10}" y="23">{name}</text>')
    for i in (-1,0,1):
        x = 486+264*i
        lines.append(f'<path d="M{x} 55V{height-18}" stroke="#8ea1ad"/><text x="{x}" y="49" text-anchor="middle">{i*bound:+d}</text>')
    for j,k in enumerate(groups):
        y = 74+34*j
        lines.append(f'<text x="16" y="{y+4}">{k[0]} · {k[1]}-shot · seed {k[2]}</text>')
        for r in rows:
            if key(r) != k:
                continue
            offset,col = {'low':(-9,'#087669'),'mid':(0,'#b65a00'),'high':(9,'#654bad'),'missing':(0,'#666')}[r['band']]
            v = r['mean_delta_pp']
            x = 486+264*v/bound
            lines.append(f'<circle cx="{x:.2f}" cy="{y+offset}" r="4" fill="{col}"><title>{v:+.3f} pp, n={r["n"]}</title></circle>')
    path.write_text('\n'.join(lines+['</g></svg>']),encoding='utf8')


def analyze(data, refs, slots, base, out, detail):
    summary, images, bands, requests, missing = [], [], [], [], {}
    for k,(ids,labels,few,seq) in data.items():
        c,shot,seed = k
        if not shot:
            continue
        zero = data[c,0,10][2]
        def emit(i,j,z,f,d):
            detail.writerow([*k,ids[i],ids[j],z,f,d])
        result,changes = pairs(labels,zero,few,emit if detail else None)
        expected = float(base[k]['I-AUROC_pct'])-float(base[c,0,10]['I-AUROC_pct'])
        err = result['delta_pp']-expected
        require(abs(err) < TOL_PP,(k,'AUROC identity',err))
        summary.append(dict(**identity(k),**result,identity_error_pp=err))
        if shot == 1:
            continue
        ordered = slots[k]
        sd = [disagreement(ordered,{r:refs[c,q,r] for r in set(ordered)}) for q in ids]
        tags,groups = summarize(k,labels,zero,few,changes,sd)
        bands.extend(groups)
        rows = [dict(**identity(k),query_id=q,query_relative_path=seq[i],label=labels[i],
                     zero_score_01=zero[i],few_score_01=few[i],mean_delta_pp=changes[i],
                     unique_refs=len(set(ordered)),ref_sd_01=sd[i],band=tags[i]) for i,q in enumerate(ids)]
        images.extend(rows)
        if (shot,seed)==(4,10):
            chosen,missing[c] = cases(rows)
            requests.extend(chosen)
    write(out/'pair_changes.csv',summary)
    write(out/'reference_disagreement.csv',images)
    write(out/'disagreement_summary.csv',bands)
    with (out/'case_requests.csv').open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=[*images[0],'reason'],lineterminator='\n')
        w.writeheader()
        w.writerows(requests)
    plot(out/'disagreement.svg',bands)
    return dict(shortfalls=missing,case_count=len(requests),image_rows=len(images),few_groups=len(summary))


def preview_plot(path, rows):
    """Compare all seeds on one axis; the bars show the mean of three deltas."""
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="472" viewBox="0 0 840 472">',
             '<rect width="840" height="472" fill="#fafbf9"/>',
             '<g font-family="Arial,sans-serif" fill="#162c43" font-size="14">',
             '<text x="26" y="35" font-size="21" font-weight="bold">Image AUROC change vs. zero-shot</text>',
             '<text x="26" y="60">Bars: mean of 3 seeds (pp)    /    Dots: individual seeds 10, 20, 30</text>']
    for d in range(-15,11,5):
        x = 544+20*d
        color = '#344c63' if d==0 else '#d9e2e6'
        lines.append(f'<path d="M{x} 96V444" stroke="{color}"/><text x="{x}" y="88" text-anchor="middle">{d:+d}</text>')
    for i,c in enumerate(('screw','grid','bottle')):
        y = 119+118*i
        lines.append(f'<text x="26" y="{y+36}" font-weight="bold">{c}</text>')
        for j,shot in enumerate((1,2,4)):
            h = y+32*j
            ds = [r['delta_pp'] for r in rows if r['category']==c and r['shot']==shot]
            m = st.mean(ds)
            color = '#cb6843' if m<0 else '#108578'
            lines.append(f'<text x="112" y="{h+5}">{shot}-shot</text>')
            lines.append(f'<rect x="{544+20*min(m,0)}" y="{h-7}" width="{20*abs(m)}" height="14" fill="{color}" rx="2"/>')
            lines.append(f'<text x="812" y="{h+5}" text-anchor="end" font-weight="bold">{m:+.2f}</text>')
            for d in ds:
                lines.append(f'<circle cx="{544+20*d}" cy="{h}" r="4" fill="#152d45" stroke="white"/>')
    path.write_text('\n'.join(lines+['</g></svg>']),encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['preview','sample','data'])
    parser.add_argument('--input', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--pairs',action='store_true',help='also write every pair to local CSV')
    args = parser.parse_args()
    folder = args.input or HERE/args.mode
    out = args.out or HERE/('results' if args.mode=='data' else 'B_'+args.mode)
    base,slots,paths,stats = index()
    files = [BASE,SLOTS,MAE,Path(__file__)]
    out.mkdir(exist_ok=True,parents=True)
    info = dict(mode=args.mode,command='python3 ' + ' '.join(sys.argv),version=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),tolerance_pp=TOL_PP)
    if args.mode=='preview':
        rows = preview(base,slots,stats)
        write(out/'net_changes.csv',rows)
        preview_plot(out/'net_changes.svg',rows)
    else:
        data,refs,audit = inputs(folder,base,slots,paths,args.mode=='sample')
        files += [folder/'image_scores.csv',folder/'single_reference_scores.csv',META]
        files += [FUSION/'query_order'/f'{c}.json' for c in sorted({k[0] for k in data})]
        files += [folder/f for f in ('manifest.json','checks.json') if (folder/f).exists()]
        write(out/'B_metric_checks.csv',audit)
        if args.pairs:
            with (out/'pair_details.csv').open('w',encoding='utf8',newline='') as f:
                w = csv.writer(f,lineterminator='\n')
                w.writerow(['category','shot','seed','abnormal_id','normal_id','zero_credit','few_credit','delta_credit'])
                info.update(analyze(data,refs,slots,base,out,w))
        else:
            info.update(analyze(data,refs,slots,base,out,None))
    info['sha256'] = {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.name):
                      hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (out/'B_run.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print(args.mode,'OK',out)


if __name__ == '__main__':
    main()
