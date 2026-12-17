from cpu_full_stability import *
with torch.inference_mode():
 tests=json.loads((ROOT/'manifest.json').read_text())['tests'];out=OUT/'zero_shot';out.mkdir(exist_ok=True);maps=np.lib.format.open_memmap(out/'maps.npy',mode='w+',dtype=np.float32,shape=(160,518,518));scores=[]
 for i,x in enumerate(tests):
  d=torch.load(CACHE/('test_'+x['id']+'.pt'),weights_only=True);a=gaussian_filter(((d['vm']+d['tm'])/2)[0].numpy(),sigma=4);maps[i]=a;scores.append(float((d['vg'].item()+d['tg'].item()+a.max())/3))
 maps.flush();masks=np.load(OUT/'masks.npy',mmap_mode='r');im=ranking_metrics([x['defect']!='good' for x in tests],scores);pix=ranking_metrics(masks,maps);r={'shot':0,'I_AUROC':im['AUROC'],'I_AP':im['AP'],'P_AUROC':pix['AUROC'],'P_AP':pix['AP']};(out/'metrics.json').write_text(json.dumps(r,indent=2));(out/'scores.json').write_text(json.dumps(scores));print(r)
