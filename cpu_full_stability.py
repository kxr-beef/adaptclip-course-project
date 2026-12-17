from cpu_demo import *
from adaptcliplib import PQAdapter
import time,gc,csv
ROOT=Path('screw_full');OUT=Path('results/AdaptCLIP_完整螺丝稳定性');OUT.mkdir(parents=True,exist_ok=True);CACHE=ROOT/'features';CACHE.mkdir(exist_ok=True)
def ranking_metrics(y,s):
 y=np.asarray(y).ravel().astype(np.uint8);s=np.asarray(s).ravel();order=np.argsort(-s,kind='stable');ys=y[order];ss=s[order];ends=np.r_[np.flatnonzero(np.diff(ss)),len(ss)-1];tp=np.cumsum(ys,dtype=np.int32)[ends].astype(np.float64);fp=ends+1-tp;pos=float(y.sum());neg=len(y)-pos
 ap=float(np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/pos) if pos else None
 auc=float(np.trapz(np.r_[0,tp]/pos,np.r_[0,fp]/neg)) if pos and neg else None
 return {'AP':ap,'AUROC':auc}
def main():
 torch.set_num_threads(4);torch.manual_seed(10);manifest=json.loads((ROOT/'manifest.json').read_text());tests=manifest['tests'];trials=manifest['trials'];size=518
 refs={r['source']:r for t in trials for r in t['references']};all_items=[{'key':'test_'+x['id'],**x} for x in tests]+[{'key':'ref_'+Path(r['image']).stem,**r} for r in refs.values()]
 prep=transforms.Compose([transforms.Resize((size,size),interpolation=transforms.InterpolationMode.BICUBIC,antialias=None),transforms.ToTensor(),transforms.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
 with torch.inference_mode():
  missing=[x for x in all_items if not (CACHE/(x['key']+'.pt')).exists()]
  if missing:
   print('FEATURE STAGE',len(missing),flush=True);model,_=adaptcliplib.load('ViT-L/14@336px',device='cpu');model.visual.DAPM_replace(DPAM_layer=20)
   text=TextualAdapter(model,size,12);visual=VisualAdapter(size,14,input_dim=768,reduction=4);ck=torch.load(str(Path(__file__).resolve().parent.parent.parent / '权重' / 'epoch_15.pth'),map_location='cpu',weights_only=True);text.load_state_dict(ck['textual_learner']);visual.load_state_dict(ck['visual_learner']);model.eval();text.eval();visual.eval();text.prepare_static_text_feature(model);pr,to=text();learned=model.encode_text_learn(pr,to).float()
   for j,x in enumerate(missing):
    for retry in range(180):
     try:
      image=Image.open(x['image']).convert('RGB');image.load();break
     except (FileNotFoundError,OSError):time.sleep(5)
    else:raise RuntimeError('Image download not ready: '+x['image'])
    f,p=model.encode_image(prep(image).unsqueeze(0),[6,12,18,24],DPAM_layer=20);d={'f':f,'p':p}
    if x['key'].startswith('test_'):
     vl,vm=visual(f,p,text.static_text_features);tl,tm=text.compute_global_local_score(f,p,learned);d.update(vg=vl.softmax(-1)[:,1],tg=tl.softmax(-1)[:,1],vm=vm[:,1],tm=tm[:,1])
    torch.save(d,CACHE/(x['key']+'.pt'));print('features',j+1,'/',len(missing),x['key'],flush=True)
   del model,text,visual,ck,learned,pr,to,f,p,d;gc.collect()
  ck=torch.load(str(Path(__file__).resolve().parent.parent.parent / '权重' / 'epoch_15.pth'),map_location='cpu',weights_only=True);pq=PQAdapter(size,14,context=True,input_dim=768,mid_dim=128,layers_num=4);pq.load_state_dict(ck['pq_learner']);pq.eval();del ck
  masks=np.lib.format.open_memmap(OUT/'masks.npy',mode='w+',dtype=np.uint8,shape=(160,size,size))
  for i,x in enumerate(tests):masks[i]=0 if not x['mask'] else np.array(Image.open(x['mask']).convert('L').resize((size,size),Image.Resampling.NEAREST))>0
  masks.flush();labels=np.array([x['defect']!='good' for x in tests]);results=[]
  for trial in trials:
   for k in [1,2,4]:
    name=f"seed{trial['seed']}_{k}shot";folder=OUT/name;folder.mkdir(exist_ok=True)
    if (folder/'metrics.json').exists():results.append(json.loads((folder/'metrics.json').read_text()));continue
    rds=[torch.load(CACHE/('ref_'+Path(r['image']).stem+'.pt'),weights_only=True) for r in trial['references'][:k]]
    rf=torch.stack([d['f'] for d in rds],dim=1);rp=[torch.stack([d['p'][l] for d in rds],dim=1) for l in range(4)]
    maps=np.lib.format.open_memmap(folder/'maps.npy',mode='w+',dtype=np.float32,shape=(160,size,size));scores=[];per=[];t=time.time()
    for i,x in enumerate(tests):
     d=torch.load(CACHE/('test_'+x['id']+'.pt'),weights_only=True);pg,pm,al=pq(d['f'],d['p'],rf,rp);pm=torch.stack([a[:,1] for a in pm]).mean(0);al=fusion_fun(al,fusion_type='harmonic_mean')[:,0]
     m=fusion_fun([d['vm'],d['tm'],pm],fusion_type='average_mean');m=fusion_fun([m,al],fusion_type='harmonic_mean');a=np.nan_to_num(gaussian_filter(m[0].numpy(),sigma=4));maps[i]=a
     pg=torch.stack([v.softmax(-1) for v in pg]).mean(0)[:,1];score=float(fusion_fun([(d['vg']+d['tg']+pg)/3,torch.tensor([float(a.max())])],fusion_type='harmonic_mean')[0]);scores.append(score)
     per.append({'id':x['id'],'defect':x['defect'],'score':score,'pixel_AP':ranking_metrics(masks[i],a)['AP'] if labels[i] else None})
     if (i+1)%20==0:print(name,i+1,'/160',round(time.time()-t),flush=True)
    maps.flush();(folder/'per_image.json').write_text(json.dumps(per,indent=2));print(name,'pixel metrics',flush=True)
    im=ranking_metrics(labels,scores);pix=ranking_metrics(masks,maps);r={'seed':trial['seed'],'shot':k,'I_AUROC':im['AUROC'],'I_AP':im['AP'],'P_AUROC':pix['AUROC'],'P_AP':pix['AP'],'seconds':time.time()-t,'references':trial['references'][:k]};(folder/'metrics.json').write_text(json.dumps(r,indent=2));results.append(r);(OUT/'results.json').write_text(json.dumps(results,indent=2));print('DONE',name,{a:b for a,b in r.items() if a not in ['references']},flush=True);del maps;gc.collect()
  (OUT/'results.json').write_text(json.dumps(results,indent=2));print('ALL FINISHED',flush=True)
if __name__=='__main__':main()
