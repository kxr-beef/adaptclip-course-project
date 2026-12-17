"""Exact CPU evaluation of the screw handoff. Run from the project root."""
import argparse, csv, hashlib, json, resource, time, sys
from pathlib import Path
start = time.perf_counter()
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, auc

parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, default=Path('AdaptCLIP_评测交接包'))
parser.add_argument('--out', type=Path, default=Path('evaluation_outputs/run'))
parser.add_argument('--limit', type=int, choices=range(1,17), default=16)
args = parser.parse_args()
root, out = args.data, args.out
out.mkdir(parents=True, exist_ok=True)
def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def save(name, obj):
    temp = out/(name+'.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(out/name)

def check(ok, info):
    if not ok:
        raise ValueError(info)

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def elapsed():
    return time.perf_counter()-start

def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)

def metrics(y, score, sorted_neg=None):
    # Only thresholds with positives contribute to integrals over recall.
    # Left/right indices include all negative-only thresholds and exact score ties.
    pos, counts = np.unique(-score[y==1], return_counts=True)
    if sorted_neg is None:
        sorted_neg = np.sort(-score.ravel())
    left = np.searchsorted(sorted_neg, pos, side='left')
    right = np.searchsorted(sorted_neg, pos, side='right')
    tp = counts.cumsum()
    before = tp-counts
    fp0, fp1 = left-before, right-tp
    dr = counts/tp[-1]
    p0 = np.divide(before, left, out=np.ones_like(dr), where=left!=0)
    p1 = tp/right
    roc = 1 - np.sum(dr*(fp0+fp1)*0.5)/(y.size-tp[-1])
    return dict(AUROC=float(roc), AUPR=float(np.sum(dr*(p0+p1)*0.5)), AP=float(np.sum(dr*p1)))

def validate(y,s):
    p,r,_ = precision_recall_curve(y,s)
    check((p[-1],r[-1])==(1,0),'PR endpoint')
    exact = metrics(y,s)
    ref = [roc_auc_score(y,s),auc(r,p),average_precision_score(y,s)]
    np.testing.assert_allclose(list(exact.values()),ref,atol=1e-12,rtol=0)
    return exact

def prepare():
    manifest = root/'file_manifest.json'
    entries = read(manifest)
    seen=set()
    for row in entries:
        rel=Path(row['path'])
        check(not rel.is_absolute() and '..' not in rel.parts and rel not in seen,rel)
        seen.add(rel)
        f=root/rel
        check(f.stat().st_size==row['bytes'] and digest(f)==row['sha256'],f)
    print('SHA256 OK',len(entries),elapsed())
    tests=read(root/'experiment_manifest.json')['tests']
    labels=np.array([t['label'] for t in tests])
    check(len(tests)==len(set(t['id'] for t in tests))==160 and
          np.bincount(labels).tolist()==[41,119],'labels')
    for i,t in enumerate(tests):
        check(t['index']==i and Path(t['image']).stem=='test_'+t['id'],t)
        with Image.open(root/t['image']) as im:
            im.verify()
    audit=dict(files=len(entries),bytes=sum(e['bytes'] for e in entries),sha256=digest(manifest),
               normal=41,abnormal=119,groups={})
    groups={}
    shape=(160,518,518)
    for seed,shot in [(0,0)]+[(s,k) for s in range(10,51,10) for k in (1,2,4)]:
        name=f'seed{seed}_{shot}shot' if shot else 'zero_shot'
        d=root/'predictions'/name
        old=read(d/'metrics.json')
        if shot:
            rec=read(d/'per_image.json')
            check([(v['id'],v['defect']) for v in rec]==[(t['id'],t['defect']) for t in tests],name)
            scores=np.array([v['score'] for v in rec])
            refs=[v['source'] for v in old['references']]
            check((old['seed'],old['shot'])==(seed,shot) and len(set(refs))==len(refs)==shot,name)
            if shot>1:
                check(refs[:shot//2]==audit['groups'][f'seed{seed}_{shot//2}shot']['refs'],name)
        else:
            scores=np.array(read(d/'scores.json'))
            refs=[]
        check(scores.shape==(160,) and np.isfinite(scores).all(),name)
        maps=np.load(d/'maps.npy',mmap_mode='r')
        check(maps.shape==shape and maps.dtype==np.float32 and np.isfinite(maps).all(),name)
        audit['groups'][name]=dict(refs=refs,score_range=[scores.min(),scores.max()],
             map_range=[float(maps.min()),float(maps.max())],order='id+defect' if shot else 'manifest only')
        del maps
        groups[name]=(seed,shot,d,old,scores)
    print('order, scores, maps OK',elapsed())
    new=np.zeros(shape,np.uint8)
    oldmask=np.load(root/'masks.npy',mmap_mode='r')
    official=np.load(root/'masks_official_bilinear.npy',mmap_mode='r')
    check(new.shape==oldmask.shape==official.shape,'mask shape')
    nearest_diff=0
    for i,t in enumerate(tests):
        if t['label']:
            check(Path(t['mask']).stem=='mask_'+t['id'],t)
            with Image.open(root/t['mask']) as im:
                binary=im.convert('L').point(lambda v: 255 if v else 0)
            new[i]=np.asarray(binary.resize((518,518),Image.Resampling.BILINEAR))>127.5
            nn=np.asarray(binary.resize((518,518),Image.Resampling.NEAREST))>127.5
        else:
            nn=0
        nearest_diff+=int(np.count_nonzero(nn!=oldmask[i]))
    audit.update(pixels=new.size, positives=int(new.sum()),old_positives=int(oldmask.sum()),
                 nearest_diff=nearest_diff, official_diff=int(np.count_nonzero(new!=official)),
                 changed=int(np.count_nonzero(new!=oldmask)))
    print('mask',nearest_diff,audit['official_diff'],audit['changed'],elapsed())
    check(audit['official_diff']==0 and audit['changed']==1378,'mask mismatch')
    toy=validate(np.array([1,0,1,0]),np.array([.9,.8,.8,.1]))
    np.testing.assert_allclose(list(toy.values()),[.875,11/12,5/6])
    audit['toy']=toy
    validate(np.array([0,1,0,1]),np.array([.9,.8,.7,.6]))
    audit['prep_seconds']=elapsed()
    save('audit.json',audit)
    return groups,labels,new,oldmask,digest(manifest)+digest(Path(__file__))

def run():
    groups,labels,new,oldmask,key=prepare()
    rows=[]
    for name,(seed,shot,d,old,scores) in list(groups.items())[:args.limit]:
        t=elapsed()
        path=out/(name+'.json')
        image=validate(labels,scores)
        if path.exists() and (cached:=read(path))['key']==key:
            row=cached['row']
            print('resume',name)
        else:
            maps=np.load(d/'maps.npy',mmap_mode='r')
            neg=-maps.ravel()
            neg.sort()
            pixel=metrics(new,maps,neg)
            prior=metrics(oldmask,maps,neg)
            del neg,maps
            row=dict(group=name,seed=seed or '',shot=shot)
            for prefix,vals in [('I_',image),('P_',pixel),('nearest_P_',prior)]:
                row.update({prefix+k:v for k,v in vals.items()})
            for k in ['I_AUROC','I_AP','P_AUROC','P_AP']:
                row['old_'+k]=old[k]
                row['delta_'+k+'_pp']=100*(row[k]-old[k])
            row['seconds']=elapsed()-t
            row['peak_MiB_to_date']=peak()
        for k in ['I_AUROC','I_AP','P_AUROC','P_AP']:
            actual=row[k if k.startswith('I') else 'nearest_'+k]
            check(abs(actual-old[k])<1e-8,(name,k,actual,old[k]))
        if not shot:
            for k,expected in zip(['I_AUROC','I_AUPR','P_AUROC','P_AUPR'],[85.8578,93.8389,97.8954,28.7522]):
                check(abs(row[k]*100-expected)<.00005,(k,row[k]))
        save(path.name,dict(key=key,row=row))
        rows.append(row)
        print(name,*(round(row[k]*100,6) for k in ['I_AUROC','I_AUPR','P_AUROC','P_AUPR']),round(elapsed(),3),peak())
    save('runtime.json',dict(seconds=elapsed(),peak_MiB=peak(),groups=len(rows)))
    if len(rows)==16:
        save('results.json',rows)

if __name__=='__main__':
    run()
