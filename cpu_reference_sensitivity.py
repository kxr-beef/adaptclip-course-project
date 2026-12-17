from cpu_demo import *
import time, hashlib
from adaptcliplib import PQAdapter

def run():
 torch.set_num_threads(4);torch.manual_seed(10)
 out=Path('results/AdaptCLIP_参考敏感性');out.mkdir(parents=True,exist_ok=True)
 items=json.loads(Path('screw_samples/manifest.json').read_text()); results=[]
 size=518;start=time.time()
 with torch.inference_mode():
  model,_=adaptcliplib.load('ViT-L/14@336px',device='cpu');model.visual.DAPM_replace(DPAM_layer=20)
  text=TextualAdapter(model,size,12);visual=VisualAdapter(size,14,input_dim=768,reduction=4)
  ck=torch.load(str(Path(__file__).resolve().parent.parent.parent / '权重' / 'epoch_15.pth'),map_location='cpu',weights_only=True)
  text.load_state_dict(ck['textual_learner']);visual.load_state_dict(ck['visual_learner'])
  pq=PQAdapter(size,14,context=True,input_dim=768,mid_dim=128,layers_num=4);pq.load_state_dict(ck['pq_learner']);pq.eval()
  model.eval();text.eval();visual.eval();text.prepare_static_text_feature(model)
  prompts,tokens=text();learned=model.encode_text_learn(prompts,tokens).float()
  prep=transforms.Compose([transforms.Resize((size,size),interpolation=transforms.InterpolationMode.BICUBIC,antialias=None),transforms.ToTensor(),transforms.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
  cache={}
  for item in items:
   im=Image.open(item['image']).convert('RGB');cache[item['id']]=model.encode_image(prep(im).unsqueeze(0),[6,12,18,24],DPAM_layer=20)
  references=json.loads(Path('screw_samples/references_fixed.json').read_text())
  for reference in references:
   ref=Image.open(reference['image']).convert('RGB')
   rf,rp=model.encode_image(prep(ref).unsqueeze(0),[6,12,18,24],DPAM_layer=20)
   rp=[x.unsqueeze(1) for x in rp];rf=rf.unsqueeze(1)
   for item in items:
    t=time.time();im=Image.open(item['image']).convert('RGB');f,p=cache[item['id']]
    vl,vm=visual(f,p,text.static_text_features);tl,tm=text.compute_global_local_score(f,p,learned)
    pg,pm,align=pq(f,p,rf,rp)
    pm=torch.stack([x[:,1] for x in pm]).mean(0)
    align=fusion_fun(align,fusion_type='harmonic_mean')[:,0]
    amap=fusion_fun([vm[:,1],tm[:,1],pm],fusion_type='average_mean')
    amap=fusion_fun([amap,align],fusion_type='harmonic_mean')
    amap=gaussian_filter(amap[0].numpy(),sigma=4)
    pg=torch.stack([x.softmax(-1) for x in pg]).mean(0)[:,1]
    score=float(fusion_fun([(vl.softmax(-1)[:,1]+tl.softmax(-1)[:,1]+pg)/3,torch.tensor([float(amap.max())])],fusion_type='harmonic_mean')[0])
    mask=np.zeros((size,size),dtype=bool) if not item['mask'] else np.array(Image.open(item['mask']).convert('L').resize((size,size),Image.Resampling.NEAREST))>0
    peak=np.unravel_index(amap.argmax(),amap.shape)
    r={**item,'reference':reference['id'],'score':score,'map_max':float(amap.max()),'peak_inside_gt':bool(mask[peak]) if mask.any() else None,'seconds':round(time.time()-t,2)}
    np.save(out/(reference['id']+'_'+item['id']+'_map.npy'),amap)
    results.append(r);(out/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8');print(reference['id'],item['id'],score,flush=True)
 print('finished',round(time.time()-start,1),flush=True)
if __name__=='__main__':run()
